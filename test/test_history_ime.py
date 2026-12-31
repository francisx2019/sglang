#!/usr/bin/env python3
"""验证 HISTORY（输入法历史草稿）在真实服务上的效果。

客户端只发送 HTTP 请求，不直接使用 GPU 或更改服务配置。服务需以
    MODEL_DIR=/path/to/qwen35-fp8 bash launch_qwen35_fp8.sh
启动；否则脚本会提示并退出。

用法：
    python3 test_history_ime.py                  # 五个数据集，32/64 并发，各两轮
    python3 test_history_ime.py --dataset MIXED_real --limit 64 --repeat 1
    python3 test_history_ime.py --suite all --quick  # 原有手写用例，跳过快连打
    python3 test_history_ime.py --output results/ime-run.csv

所有数据集、并发档位和配置汇总为一个 CSV；默认写到脚本旁的 ime-test-results/。
"""

import argparse
import csv
import http.client
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from math import isfinite
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter
from typing import NamedTuple
from unicodedata import combining, east_asian_width
from uuid import uuid4

PREFIX = (
    "键盘布局：{layout} 键。你是中文输入法。请把下面的按键转换成三个中文候选，按可能性从高到低排列，"
    "用 # 隔开，不要解释。例：nihao→你好#拟好，woyaohuijia→我要回家。"
    "九键映射：2=abc,3=def,4=ghi,5=jkl,6=mno,7=pqrs,8=tuv,9=wxyz。\n按键：{keys}\n候选："
)
# 这个模板用于演示“草稿全部被接受”，是合成样例，不是线上真实 Prompt。
SYNTHETIC = "请将输入法按键转换成中文候选。9 键输入：{keys}\n候选：我今天"

DOC_CASES = (
    ("26键", 26, "wojintianwan", "wojintianwans", PREFIX),
    ("9键", 9, "965468426926", "9654684269267", PREFIX),
    ("9键-全中(合成)", None, "965468426926", "9654684269267", SYNTHETIC),
)

KEYPAD = str.maketrans("abcdefghijklmnopqrstuvwxyz", "22233344455566677778889999")
EXTRA_CASES = (
    ("26键·明天见", 26, "mingtianji", "mingtianjian", PREFIX),
    ("26键·谢谢帮忙", 26, "xiexinidebangzh", "xiexinidebangzhu", PREFIX),
    ("26键·晚饭", 26, "wanfanchi", "wanfanchishenme", PREFIX),
    *(
        (name, 9, old.translate(KEYPAD), new.translate(KEYPAD), PREFIX)
        for name, old, new in (
            ("9键·早上好", "zaoshangha", "zaoshanghao"),
            ("9键·周末去哪", "zhoumoquna", "zhoumoqunali"),
            ("9键·每天跑步", "womeitian", "womeitiandupaobu"),
        )
    ),
)

SESSION_HEADER = "x-sgl-ime-session-id"
SEQUENCE_HEADER = "x-sgl-ime-seq"
KEYS_HEADER = "x-sgl-ime-keys"
BENCH_ROOT = Path(__file__).resolve().with_name("ime-pinyin-bench")
DATASETS = ("B1_short", "B2_med_ap", "B3_long", "B4_ultralong", "MIXED_real")
PINYIN_FIELD = re.compile(r"\[PY(26|9)\]")


class DatasetCase(NamedTuple):
    line: int
    prefix_ids: list[int]
    full_ids: list[int]
    keys: str
    gt: str

    @property
    def history_skip_reason(self):
        if len(self.keys) < 2:
            return "首轮无按键"
        if len(self.keys) > 256:
            return "会话按键超长"
        return None


class Result(NamedTuple):
    output_ids: list
    text: str
    prompt_ids: list
    cached_tokens: int
    meta: dict
    ttft_ms: float
    total_ms: float
    decode_ms: float | None

    @property
    def tpot_ms(self):
        tokens_after_first = len(self.output_ids) - 1
        if self.decode_ms is None or tokens_after_first <= 0:
            return None
        return self.decode_ms / tokens_after_first


def api(port, path, body=None, headers=None, timeout=120):
    with closing(
        http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    ) as conn:
        conn.request("POST" if body is not None else "GET", path, body, headers or {})
        with conn.getresponse() as response:
            return response.status, response.read()


def generate(port, prompt, salt, limit, ime=None, stream=True, *, stop_id=None):
    headers = {"Content-Type": "application/json"}
    if ime is not None:
        session, seq, keys = ime
        headers.update(
            {
                SESSION_HEADER: session,
                SEQUENCE_HEADER: str(seq),
                KEYS_HEADER: keys,
                "Accept": "text/event-stream" if stream else "application/json",
            }
        )
    sampling = {"temperature": 0, "max_new_tokens": limit}
    if stop_id is not None:
        sampling.update(stop_token_ids=[stop_id], skip_special_tokens=False)
    if stream:
        sampling["stream_interval"] = 1
    body = json.dumps(
        {
            "text" if isinstance(prompt, str) else "input_ids": prompt,
            "cache_salt": salt,
            "stream": stream,
            "return_prompt_token_ids": True,
            "sampling_params": sampling,
        }
    ).encode()

    start = perf_counter()
    if not stream:
        status, raw = api(port, "/generate", body, headers)
        if status != 200:
            raise RuntimeError(f"HTTP {status}: {raw[:800].decode(errors='replace')}")
        out = json.loads(raw)
        meta = out["meta_info"]
        assert meta["finish_reason"]["type"] in ("stop", "length"), meta
        return Result(
            out["output_ids"],
            out["text"],
            out["prompt_token_ids"],
            meta["cached_tokens"],
            meta,
            0.0,
            (perf_counter() - start) * 1000,
            None,
        )

    first_at = last_token_at = done_at = None
    seen_tokens = 0
    last = None
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=120)) as conn:
        conn.request("POST", "/generate", body=body, headers=headers)
        with conn.getresponse() as response:
            if response.status != 200:
                detail = response.read(2048).decode(errors="replace")
                raise RuntimeError(f"HTTP {response.status}: {detail}")
            if response.headers.get_content_type() != "text/event-stream":
                raise RuntimeError("/generate 没有返回 SSE 流")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                received_at = perf_counter()
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done_at = received_at
                    break
                event = json.loads(payload)
                if "error" in event:
                    raise RuntimeError(f"流内错误：{event['error']}")
                token_count = len(event.get("output_ids", ()))
                if token_count > seen_tokens:
                    if first_at is None:
                        first_at = received_at
                    last_token_at = received_at
                    seen_tokens = token_count
                last = event
    if done_at is None or last is None:
        raise RuntimeError("SSE 流未返回完整输出和 [DONE]")
    meta = last["meta_info"]
    assert meta["completion_tokens"] == len(last["output_ids"]), meta
    return Result(
        last["output_ids"],
        last["text"],
        last["prompt_token_ids"],
        meta["cached_tokens"],
        meta,
        (first_at - start) * 1000 if first_at is not None else float("nan"),
        (done_at - start) * 1000,
        (
            (last_token_at - first_at) * 1000
            if last_token_at is not None and first_at is not None
            else None
        ),
    )


def fetch_info(port):
    try:
        status, raw = api(port, "/server_info", timeout=10)
    except OSError as exc:
        raise SystemExit(
            f"连不上 http://127.0.0.1:{port}（{exc}）。请先用 launch_qwen35_fp8.sh 启动服务。"
        )
    if status != 200:
        raise SystemExit(
            f"无法访问 http://127.0.0.1:{port}/server_info（HTTP {status}）"
        )
    return json.loads(raw)


def require_history(info, port):
    if info.get("speculative_algorithm") != "HISTORY":
        print(
            f"当前 {port} 服务未启用 HISTORY（speculative_algorithm={info.get('speculative_algorithm')!r}）。"
        )
        print("请先按下面方式重启服务，再运行本脚本：")
        print("  MODEL_DIR=/path/to/qwen35-fp8 bash launch_qwen35_fp8.sh")
        print("（Decode CUDA 图会被自动关闭，Prefill 图仍保留；可用 PORT 指定端口。）")
        sys.exit(2)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b)) + 1


def rounds_of(result, history):
    if history and "spec_verify_ct" in result.meta:
        return result.meta["spec_verify_ct"]
    return max(len(result.output_ids) - 1, 0)


def run_case(port, case, limit, pool, concurrency, *, history_first):
    name, layout, old_keys, new_keys, render = case
    old_prompt = render.format(layout=layout, keys=old_keys)
    new_prompt = render.format(layout=layout, keys=new_keys)

    def measure(use_history):
        sessions = [
            (uuid4().hex, str(uuid4()) if use_history else None)
            for _ in range(concurrency)
        ]
        barrier = Barrier(concurrency)

        def turn(prompt, seq, keys, stream):
            def send(session):
                salt, sid = session
                ime = (sid, seq, keys) if sid is not None else None
                barrier.wait()
                return generate(port, prompt, salt, limit, ime=ime, stream=stream)

            return list(pool.map(send, sessions))

        seeds = turn(old_prompt, 1, old_keys, stream=False)
        latest = turn(new_prompt, 2, new_keys, stream=True)
        return list(zip(seeds, latest, strict=True))

    arms = {
        use_history: measure(use_history)
        for use_history in (history_first, not history_first)
    }
    return [
        compare_case(name, control_seed, control, history_seed, history)
        for (control_seed, control), (history_seed, history) in zip(
            arms[False], arms[True], strict=True
        )
    ]


def compare_case(name, control_seed, control, history_seed, history):
    seq = history.meta.get("ime_request_seq")
    assert seq == 2, f"回包缺少正确的 ime_request_seq：{seq!r}"
    assert history.prompt_ids == control.prompt_ids, f"{name} 的对照输入不一致"
    assert history.cached_tokens == control.cached_tokens, (
        history.cached_tokens,
        control.cached_tokens,
    )

    accepted = history.meta.get("spec_num_correct_drafts", 0)
    proposed = history.meta.get("spec_num_proposed_drafts", 0)
    diff = first_diff(control.output_ids, history.output_ids)
    row = {
        "case": name,
        "tokens": len(control.output_ids),
        "match": diff is None and control.text == history.text,
        "diff_at": diff,
        "accepted": accepted,
        "proposed": proposed,
        "cache": history.cached_tokens,
        "rounds_before": rounds_of(control, False),
        "rounds_after": rounds_of(history, True),
        "ttft_before": control.ttft_ms,
        "ttft_after": history.ttft_ms,
        "total_before": control.total_ms,
        "total_after": history.total_ms,
        "seed_match": control_seed.output_ids == history_seed.output_ids,
        "control": control,
        "history": history,
    }
    return row


def load_dataset(path, tokenizer, boundary, limit):
    cases = []
    seen = set()
    with path.open(encoding="utf-8") as records:
        for line, record in enumerate(records, 1):
            if not record.strip():
                continue
            row = json.loads(record)
            prompt = row["prompt"]
            fields = list(PINYIN_FIELD.finditer(prompt))
            full_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            if (
                row["id"] in seen
                or len(fields) != 1
                or not prompt.endswith("[CF]")
                or len(full_ids) != row["prompt_tokens"]
            ):
                raise ValueError(
                    f"{path.name}:{line}：重复 ID 或 Prompt 格式/token 数不符"
                )
            seen.add(row["id"])
            field = fields[0]
            end = boundary.search(prompt, field.end())
            if end is None:
                raise ValueError(f"{path.name}:{line}：缺少拼音字段结束标签")
            key_pattern = r"[A-Za-z]" if field[1] == "26" else r"[2-9]"
            keys = list(re.finditer(key_pattern, prompt[field.end() : end.start()]))
            if not keys:
                raise ValueError(f"{path.name}:{line}：没有有效拼音按键")
            cut = field.end() + keys[-1].start()
            prefix_ids = tokenizer.encode(
                prompt[:cut] + prompt[cut + 1 :], add_special_tokens=False
            ).ids
            cases.append(
                DatasetCase(
                    line, prefix_ids, full_ids, "".join(k[0] for k in keys), row["gt"]
                )
            )
            if len(cases) == limit:
                break
    if not cases:
        raise ValueError(f"{path.name}：数据集为空")
    return cases


def replay_dataset(port, dataset, cases, concurrency, limit, stop_id, *, history):
    def pair(case):
        salt = uuid4().hex
        sid = str(uuid4()) if history and case.history_skip_reason is None else None
        results = []
        for seq, ids, keys in (
            (1, case.prefix_ids, case.keys[:-1]),
            (2, case.full_ids, case.keys),
        ):
            ime = (sid, seq, keys) if sid else None
            try:
                result = generate(port, ids, salt, limit, ime=ime, stop_id=stop_id)
            except (
                OSError,
                http.client.HTTPException,
                RuntimeError,
                ValueError,
            ) as exc:
                raise RuntimeError(
                    f"{dataset}:{case.line} 第 {seq} 轮请求失败（{type(exc).__name__}）"
                ) from None
            if (
                result.prompt_ids != ids
                or result.meta.get("ime_request_seq") != (seq if sid else None)
                or (result.meta.get("finish_reason") or {}).get("type")
                not in ("stop", "length")
                or not 0 < len(result.output_ids) <= limit
            ):
                raise RuntimeError(f"{dataset}:{case.line} 第 {seq} 轮回包与请求不匹配")
            results.append(result)
        return results

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(pair, cases))


def dataset_answer(result):
    return result.text.removesuffix("<|endoftext|>").removesuffix("<|im_end|>")


def run_dataset(args, info, concurrencies, report):
    if info.get("incremental_streaming_output"):
        raise SystemExit(
            "数据集计时需要累计式 SSE，请关闭服务的 incremental streaming。"
        )
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise SystemExit(
            "数据集模式需要 tokenizers，请在运行脚本的 Python 环境安装后重试。"
        ) from None

    tokenizer = Tokenizer.from_file(str(args.bench_root / "model/tokenizer.json"))
    tags = sorted(
        (
            str(t)
            for t in tokenizer.get_added_tokens_decoder().values()
            if str(t).startswith("[")
        ),
        key=len,
        reverse=True,
    )
    stop_id = tokenizer.token_to_id("<|im_end|>")
    if not tags or stop_id is None:
        raise SystemExit("数据集 tokenizer 缺少字段标签或 <|im_end|>。")
    boundary = re.compile("|".join(map(re.escape, tags)))
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    capacity = info.get("max_running_requests")
    if isinstance(capacity, int) and max(concurrencies) > capacity:
        print(
            f"注意：服务 max_running_requests={capacity}，超额客户端会话会排队，TTFT 包含等待。"
        )
    print(
        "以补最后一键的第二轮汇总四项 P50；MIXED_real 与前四桶重叠，单独统计。",
        flush=True,
    )

    failed = False
    summary = []
    for name in names:
        path = args.bench_root / "profiling_data/primary" / f"{name}.jsonl"
        cases = load_dataset(path, tokenizer, boundary, args.limit)
        fallback = Counter(
            c.history_skip_reason for c in cases if c.history_skip_reason
        )
        print(
            f"\n{name}: {len(cases)} 条，HISTORY 无草稿回退 {sum(fallback.values())} 条 {dict(fallback)}",
            flush=True,
        )
        for concurrency in concurrencies:
            if len(cases) < concurrency:
                print(
                    f"注意：只有 {len(cases)} 条，达不到 {concurrency} 个并发会话。",
                    flush=True,
                )
            prefix = cases[: max(12, 2 * concurrency)]
            print(
                f"{name} 并发 {concurrency}：双组各预热 {len(prefix)} 条，正式跑 {args.repeat} 轮。",
                flush=True,
            )
            rows = []
            pair_times = {"control": [], "history": []}
            exact = Counter()
            capped = Counter()
            output_diffs = seed_diffs = cache_diffs = 0
            for trial in range(args.repeat + 1):
                order = (False, True) if trial % 2 == 0 else (True, False)
                arms = {
                    enabled: replay_dataset(
                        args.port,
                        name,
                        prefix if trial == 0 else cases,
                        concurrency,
                        args.max_new_tokens,
                        stop_id,
                        history=enabled,
                    )
                    for enabled in order
                }
                if trial == 0:
                    continue
                for case, (control_seed, control), (history_seed, history) in zip(
                    cases, arms[False], arms[True], strict=True
                ):
                    rows.append({"control": control, "history": history})
                    output_diffs += (
                        control.output_ids != history.output_ids
                        or control.text != history.text
                    )
                    seed_diffs += control_seed.output_ids != history_seed.output_ids
                    cache_diffs += control.cached_tokens != history.cached_tokens
                    for key, seed, full in (
                        ("control", control_seed, control),
                        ("history", history_seed, history),
                    ):
                        pair_times[key].append(seed.total_ms + full.total_ms)
                        exact[key] += dataset_answer(full) == case.gt
                        capped[key] += full.meta["finish_reason"]["type"] == "length"
                print(
                    f"{name} 并发 {concurrency}：第 {trial}/{args.repeat} 轮完成。",
                    flush=True,
                )
            metrics = summarize_latency(name, concurrency, rows)
            summary.extend(metrics)
            report.writerows(
                (
                    *row,
                    p50_ms(pair_times[key]),
                    exact[key],
                    capped[key],
                    output_diffs if key == "history" else None,
                    seed_diffs if key == "history" else None,
                    cache_diffs if key == "history" else None,
                )
                for key, row in zip(("control", "history"), metrics, strict=True)
            )
            failed |= bool(output_diffs or seed_diffs)
    print("\n指标汇总（不计预热和首轮种子请求；差异计数见 CSV）")
    print_table(SUMMARY_HEADINGS, summary)
    return int(failed)


def fast_typing(port):
    """旧流未完成时立刻发同一会话的下一轮，检查旧流被取消、新结果不被覆盖。"""
    prompt = SYNTHETIC.format(keys="96546842692")
    next_prompt = SYNTHETIC.format(keys="965468426926")
    session, salt = str(uuid4()), uuid4().hex
    body = json.dumps(
        {
            "text": prompt,
            "cache_salt": salt,
            "stream": True,
            "sampling_params": {
                "temperature": 0,
                "stream_interval": 1,
                "max_new_tokens": 64,
            },
        }
    ).encode()
    headers = {
        "Content-Type": "application/json",
        SESSION_HEADER: session,
        SEQUENCE_HEADER: "1",
        KEYS_HEADER: "96546842692",
    }
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=120)) as conn:
        conn.request("POST", "/generate", body=body, headers=headers)
        with conn.getresponse() as response:
            assert response.status == 200, response.read(2000)
            received = 0
            for line in response:
                if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                    received += 1
                    if received == 2:
                        break
            assert received == 2, "旧请求没有先产生流式片段，无法验证快连打"

            # 旧流仍未结束，立即发同一会话的下一轮。
            latest = generate(
                port, next_prompt, salt, 8, ime=(session, 2, "965468426926")
            )
            assert latest.meta.get("ime_request_seq") == 2
            assert len(latest.output_ids) == 8

            codes = []
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if "error" in event:
                    codes.append(event["error"].get("code"))
    assert 409 in codes, f"旧流未以 409 结束：{codes}"

    # 再发一轮，确认历史来自最新的第 2 轮而不是被取消的第 1 轮。
    third = generate(port, next_prompt, salt, 8, ime=(session, 3, "9654684269267"))
    assert third.meta.get("ime_request_seq") == 3
    return {"stale_codes": codes, "third_tokens": len(third.output_ids)}


def display_width(text):
    return sum(
        2 if east_asian_width(ch) in ("W", "F") else 1
        for ch in text
        if not combining(ch)
    )


def print_results(case_samples):
    headings = (
        "用例",
        "Token",
        "一致",
        "草稿",
        "缓存",
        "轮次",
        "TTFT(ms)",
        "总耗时(ms)",
    )
    rows = []
    for samples in case_samples:

        def mid(key):
            return median(row[key] for row in samples)

        def latency_pair(metric):
            before = p50_ms(row[f"{metric}_before"] for row in samples)
            after = p50_ms(row[f"{metric}_after"] for row in samples)
            return f"{before}->{after}"

        accepted = sum(row["accepted"] for row in samples)
        proposed = sum(row["proposed"] for row in samples)
        rows.append(
            (
                samples[0]["case"],
                f"{mid('tokens'):g}",
                "是" if all(r["match"] and r["seed_match"] for r in samples) else "否",
                f"{accepted}/{proposed}",
                f"{mid('cache'):g}",
                f"{mid('rounds_before'):g}->{mid('rounds_after'):g}",
                latency_pair("ttft"),
                latency_pair("total"),
            )
        )
    print("\n逐用例对照（数值为 P50；普通解码 -> HISTORY；草稿为累计接受数/提出数）")
    print_table(headings, rows)


SUMMARY_HEADINGS = (
    "数据集",
    "并发会话",
    "配置",
    "样本数",
    "Prefill TTFT P50 (ms)",
    "Decode 单步 TPOT P50 (ms/token)",
    "Decode 总耗时 P50 (ms)",
    "E2E P50 (ms/请求)",
    "草稿接受",
    "草稿提出",
    "Decode 轮次 P50 (轮/请求)",
)
REPORT_HEADINGS = SUMMARY_HEADINGS + (
    "两步 E2E P50 (ms)",
    "GT 精确匹配数",
    "达到输出上限数",
    "A/B 输出差异数",
    "A/B 首轮差异数",
    "A/B 缓存命中差异数",
)


def summarize_latency(dataset, concurrency, rows):
    cells = []
    for key, config in (("control", "普通解码（无草稿）"), ("history", "HISTORY")):
        samples = [r[key] for r in rows]
        timings = tuple(
            p50_ms(getattr(sample, metric) for sample in samples)
            for metric in ("ttft_ms", "tpot_ms", "decode_ms", "total_ms")
        )
        accepted = sum(s.meta.get("spec_num_correct_drafts", 0) for s in samples)
        proposed = sum(s.meta.get("spec_num_proposed_drafts", 0) for s in samples)
        rounds = median(rounds_of(s, history=key == "history") for s in samples)
        cells.append(
            (
                dataset,
                concurrency,
                config,
                len(samples),
                *timings,
                accepted,
                proposed,
                rounds,
            )
        )
    return cells


def p50_ms(values):
    valid = [value for value in values if value is not None and isfinite(value)]
    return f"{median(valid):.1f}" if valid else "N/A"


def print_table(headings, rows):
    cells = [headings, *(tuple(map(str, row)) for row in rows)]
    widths = [max(map(display_width, column)) for column in zip(*cells)]

    def format_row(row):
        padded = []
        for index, (value, width) in enumerate(zip(row, widths)):
            spaces = " " * (width - display_width(value))
            padded.append(value + spaces if index == 0 else spaces + value)
        return " | ".join(padded)

    print(format_row(headings))
    print("-+-".join("-" * width for width in widths))
    for row in cells[1:]:
        print(format_row(row))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--output", type=Path, help="CSV 汇总路径（不覆盖已有文件）")
    parser.add_argument(
        "--max-new-tokens", type=int, help="数据集默认 192，手写用例默认 16"
    )
    parser.add_argument("--quick", action="store_true", help="手写用例跳过快连打")
    parser.add_argument(
        "--concurrency", help="会话并发，数据集默认 32,64，手写用例默认 1"
    )
    parser.add_argument(
        "--repeat", type=int, help="正式测试轮数（数据集默认 2，手写用例默认 3）"
    )
    parser.add_argument(
        "--bench-root", type=Path, default=BENCH_ROOT, help="数据集根目录"
    )
    parser.add_argument("--limit", type=int, help="每个数据集只跑前 N 条（默认全量）")
    suites = {"new": EXTRA_CASES, "doc": DOC_CASES, "all": EXTRA_CASES + DOC_CASES}
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dataset",
        choices=("all", *DATASETS),
        default="all",
        help="数据集（默认全部）",
    )
    mode.add_argument("--suite", choices=suites, help="改用原来的手写用例组")
    args = parser.parse_args()
    dataset_mode = args.suite is None
    if args.repeat is None:
        args.repeat = 2 if dataset_mode else 3
    if args.max_new_tokens is None:
        args.max_new_tokens = 192 if dataset_mode else 16
    try:
        concurrencies = tuple(
            map(
                int, (args.concurrency or ("32,64" if dataset_mode else "1")).split(",")
            )
        )
    except ValueError:
        parser.error("--concurrency 必须是正整数或逗号分隔的整数列表")
    if min(*concurrencies, args.repeat, args.max_new_tokens) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("--concurrency、--repeat、--max-new-tokens 和 --limit 必须大于 0")
    if not dataset_mode and (len(concurrencies) != 1 or args.limit is not None):
        parser.error("手写用例仅支持一档并发，不支持 --limit")

    output = args.output
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        output = (
            Path(__file__).resolve().parent / "ime-test-results" / f"ime-{stamp}.csv"
        )
    elif output.suffix.lower() != ".csv":
        parser.error("--output 必须使用 .csv 扩展名")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        report = output.open("x", encoding="utf-8-sig", newline="", buffering=1)
    except OSError as exc:
        parser.exit(2, f"无法创建结果文件 {output}：{exc.strerror}\n")
    with report:
        writer = csv.writer(report)
        writer.writerow(REPORT_HEADINGS)
        print(f"结果文件：{output.resolve()}", flush=True)
        print(
            f"测试参数：{'--suite ' + args.suite if args.suite else '--dataset ' + args.dataset}；"
            f"并发={','.join(map(str, concurrencies))}；轮数={args.repeat}；"
            f"输出上限={args.max_new_tokens}；样本上限={args.limit or '全量'}；端口={args.port}",
            flush=True,
        )
        status = run_benchmark(args, concurrencies, suites.get(args.suite), writer)
        print(
            f"测试结束（退出码：{status}），汇总已保存到 {output.resolve()}", flush=True
        )
        return status


def run_benchmark(args, concurrencies, cases, report):
    info = fetch_info(args.port)
    require_history(info, args.port)
    print(
        "服务: {model} | 草稿上限 {d} | 检查点 {c} | 状态 {s}".format(
            model=info.get("model_path"),
            d=info.get("speculative_num_draft_tokens"),
            c=info.get("hybrid_cache_checkpoint_policy"),
            s=info.get("mamba_ssm_dtype"),
        ),
        flush=True,
    )
    if cases is None:
        return run_dataset(args, info, concurrencies, report)
    concurrency = concurrencies[0]

    # 预热：先跑一次普通 Prefill，再跑一次完整的“两轮+草稿验证”，
    # 避免把首次 JIT/内核编译的几秒算进对照。
    generate(args.port, SYNTHETIC.format(keys="wo"), uuid4().hex, 1, stream=False)
    warm_session, warm_salt = str(uuid4()), uuid4().hex
    generate(
        args.port,
        SYNTHETIC.format(keys="96546842692"),
        warm_salt,
        4,
        ime=(warm_session, 1, "96546842692"),
        stream=False,
    )
    generate(
        args.port,
        SYNTHETIC.format(keys="965468426926"),
        warm_salt,
        4,
        ime=(warm_session, 2, "965468426926"),
    )

    case_samples = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for index, case in enumerate(cases):
            samples = []
            for repeat in range(args.repeat):
                samples.extend(
                    run_case(
                        args.port,
                        case,
                        args.max_new_tokens,
                        pool,
                        concurrency,
                        history_first=(index + repeat) % 2 == 1,
                    )
                )
            case_samples.append(samples)
    rows = [row for samples in case_samples for row in samples]

    print_results(case_samples)
    summary = summarize_latency(args.suite, concurrency, rows)
    output_diffs = sum(not r["match"] for r in rows)
    seed_diffs = sum(not r["seed_match"] for r in rows)
    report.writerow((*summary[0], None, None, None, None, None, None))
    report.writerow((*summary[1], None, None, None, output_diffs, seed_diffs, 0))
    print("\n指标汇总（不计预热和首轮种子请求）")
    print_table(SUMMARY_HEADINGS, summary)

    preempt = None if args.quick else fast_typing(args.port)
    if preempt is not None:
        print()
        print(
            "快连打：旧流以 409 结束（code={}），第 3 轮正常返回 {} 个 Token。".format(
                ",".join(str(c) for c in preempt["stale_codes"]),
                preempt["third_tokens"],
            )
        )

    failures = [r["case"] for r in rows if not r["match"] or not r["seed_match"]]
    for r in rows:
        if not r["match"]:
            print()
            print(f"[{r['case']}] 第 {r['diff_at']} 个 Token 起不同：")
            print(f"  普通解码 : {r['control'].output_ids}")
            print(f"  HISTORY  : {r['history'].output_ids}")
            print(f"  普通文本 : {r['control'].text!r}")
            print(f"  投机文本 : {r['history'].text!r}")

    print()
    if failures:
        print(f"未通过：{', '.join(failures)}")
        return 1
    accepted = sum(r["accepted"] for r in rows)
    proposed = sum(r["proposed"] for r in rows)
    print(
        f"通过：{len(rows)} 组输出逐 Token 一致，累计草稿接受 {accepted}/{proposed}。"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from time import monotonic
from uuid import UUID

import msgspec

SESSION_HEADER = "x-sgl-ime-session-id"
SEQUENCE_HEADER = "x-sgl-ime-seq"
KEYS_HEADER = "x-sgl-ime-keys"

_MAX_SESSIONS = 2048
_TURN_TTL_SECONDS = 60
_MAX_HISTORY_TOKENS = 128


class ImeHistoryError(ValueError):
    def __init__(self, message: str, status_code: HTTPStatus = HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status_code = status_code


class ImeHeaders(msgspec.Struct, frozen=True):
    session_id: UUID
    seq: int
    keys: str


def read_ime_headers(headers: Mapping[str, str]) -> ImeHeaders | None:
    session = headers.get(SESSION_HEADER)
    seq = headers.get(SEQUENCE_HEADER)
    keys = headers.get(KEYS_HEADER)
    if session is None and seq is None and keys is None:
        return None
    if session is None or seq is None or keys is None:
        raise ImeHistoryError("IME requests require all three x-sgl-ime headers.")
    try:
        if len(session) not in (32, 36):
            raise ValueError
        session_id = UUID(session)
    except ValueError:
        raise ImeHistoryError("IME session ID must be a random UUIDv4.") from None
    if session_id.version != 4 or session.lower() not in (
        session_id.hex,
        str(session_id),
    ):
        raise ImeHistoryError("IME session ID must be a random UUIDv4.")
    if not re.fullmatch(r"[0-9]{1,19}", seq) or int(seq) >= 2**63:
        raise ImeHistoryError(
            "IME sequence must be a non-negative signed 64-bit integer."
        )
    if not re.fullmatch(r"[A-Za-z0-9']{1,256}", keys):
        raise ImeHistoryError(
            "IME keys must contain 1 to 256 ASCII letters, digits or apostrophes."
        )
    return ImeHeaders(session_id=session_id, seq=int(seq), keys=keys)


class ImeTurn(msgspec.Struct, eq=False):
    headers: ImeHeaders
    rid: str
    namespace: tuple[str | None, ...]
    expires_at: float
    output_tokens: tuple[int, ...] = ()


class ImeAdmission(msgspec.Struct, frozen=True):
    turn: ImeTurn
    draft_tokens: tuple[int, ...]


class ImeHistory:
    """Process-local history indexed by the caller's secret random session ID."""

    def __init__(self):
        self._turns: dict[UUID, ImeTurn] = {}

    def begin(
        self,
        headers: ImeHeaders,
        *,
        rid: str,
        namespace: tuple[str | None, ...],
    ) -> tuple[ImeAdmission, ImeTurn | None]:
        now = monotonic()
        while self._turns:
            first_id = next(iter(self._turns))
            if self._turns[first_id].expires_at > now:
                break
            del self._turns[first_id]
        previous = self._turns.get(headers.session_id)
        draft_tokens = ()
        if previous is not None:
            if headers.seq <= previous.headers.seq:
                raise ImeHistoryError("IME sequence is stale.", HTTPStatus.CONFLICT)
            if (
                headers.keys != previous.headers.keys
                and headers.keys.startswith(previous.headers.keys)
                and namespace == previous.namespace
            ):
                draft_tokens = previous.output_tokens
            del self._turns[headers.session_id]
        elif len(self._turns) >= _MAX_SESSIONS:
            raise ImeHistoryError(
                "IME session capacity exceeded.", HTTPStatus.TOO_MANY_REQUESTS
            )
        turn = ImeTurn(
            headers=headers,
            rid=rid,
            namespace=namespace,
            expires_at=now + _TURN_TTL_SECONDS,
        )
        self._turns[headers.session_id] = turn
        return ImeAdmission(turn=turn, draft_tokens=draft_tokens), previous

    def require_current(self, turn: ImeTurn) -> None:
        if self._turns.get(turn.headers.session_id) is not turn:
            raise ImeHistoryError("IME request was superseded.", HTTPStatus.CONFLICT)

    def publish(self, turn: ImeTurn, output_tokens: Sequence[int]) -> None:
        if (
            self._turns.get(turn.headers.session_id) is turn
            and monotonic() < turn.expires_at
            and len(turn.output_tokens) < _MAX_HISTORY_TOKENS
        ):
            turn.output_tokens = tuple(output_tokens[:_MAX_HISTORY_TOKENS])


def select_history_draft(
    *,
    history: tuple[int, ...],
    current: Sequence[int],
    max_tokens: int,
    stop_tokens: frozenset[int],
) -> tuple[int, ...]:
    if max_tokens <= 0 or not current or len(current) >= len(history):
        return ()
    start = len(current)
    if tuple(current) != history[:start]:
        return ()
    end = min(start + max_tokens, len(history))
    for i in range(start, end):
        if history[i] in stop_tokens:
            end = i
            break
    return history[start:end]

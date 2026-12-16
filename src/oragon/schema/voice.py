"""What a voice call reports: `VoiceEvent`."""

import typing


class VoiceEvent:
    """Something a voice call has to say. `type` is one of:

    - `"user_started"`: the caller started talking.
    - `"user_partial"`: what the caller has said so far (`text`).
    - `"user_eager"`: the caller paused; `text` is what they said if the pause
      is the end of their turn.
    - `"user_resumed"`: the caller carried on after that pause.
    - `"user_final"`: what the caller said in this stretch of speech.
    - `"turn_end"`: the caller's turn is over and the agent answers; `text`
      is the whole turn, `by` says how its end was known.
    - `"reply_started"`: the agent started answering.
    - `"audio_out"`: a piece of the agent's voice to play: `pcm` is 16-bit
      mono samples at `rate`, starting `sample_offset` samples into the reply.
      `LocalAudio` plays these for you.
    - `"reply_text"`: words of the reply, as they are heard.
    - `"flush"`: stop playing this reply now and drop what is waiting to be
      played (`LocalAudio` does this for you).
    - `"agent_paused"` / `"agent_resumed"`: the agent stopped for the caller,
      and carried on.
    - `"interrupt"`: the caller talked over the agent (`reason` `"words"`), or
      `interrupt()` was called (`"client"`).
    - `"history_truncated"`: the reply was cut off; `heard_text` is what the
      caller heard of it, and what the agent remembers saying.
    - `"tool_call"`: the agent wants a tool run: `name`, `args`, `call_id`.
      Answered for you when the call was opened with `tools=` or `on_tool=`.
    - `"reply_done"`: the reply is over; `interrupted` says whether it was cut off.
    - `"metrics"`: how long each step took, in milliseconds.
    - `"voice_notice"`: something worth knowing that does not stop the call:
      `code` and `message` say what (for example `"voice_minutes_low"`, with
      `seconds_left`).
    - `"voice_closed"`: the call is over; `voice_seconds` is its length as counted.

    `utterance` numbers the caller's stretches of speech and `reply` the
    agent's answers, so events about the same one can be matched. A field the
    engine did not send is None.
    """

    __slots__ = (
        "type",
        "utterance",
        "reply",
        "text",
        "by",
        "seq",
        "sample_offset",
        "rate",
        "pcm",
        "mode",
        "reason",
        "heard_text",
        "call_id",
        "name",
        "args",
        "interrupted",
        "eou_ms",
        "ttft_ms",
        "tts_first_ms",
        "v2v_ms",
        "barge_silence_ms",
        "voice_seconds",
        "code",
        "message",
        "seconds_left",
    )

    def __init__(
        self,
        type: str,
        utterance: typing.Optional[int] = None,
        reply: typing.Optional[int] = None,
        text: typing.Optional[str] = None,
        by: typing.Optional[str] = None,
        seq: typing.Optional[int] = None,
        sample_offset: typing.Optional[int] = None,
        rate: typing.Optional[int] = None,
        pcm: typing.Optional[bytes] = None,
        mode: typing.Optional[str] = None,
        reason: typing.Optional[str] = None,
        heard_text: typing.Optional[str] = None,
        call_id: typing.Optional[str] = None,
        name: typing.Optional[str] = None,
        args: typing.Optional[typing.Dict[str, typing.Any]] = None,
        interrupted: typing.Optional[bool] = None,
        eou_ms: typing.Optional[float] = None,
        ttft_ms: typing.Optional[float] = None,
        tts_first_ms: typing.Optional[float] = None,
        v2v_ms: typing.Optional[float] = None,
        barge_silence_ms: typing.Optional[float] = None,
        voice_seconds: typing.Optional[float] = None,
        code: typing.Optional[str] = None,
        message: typing.Optional[str] = None,
        seconds_left: typing.Optional[float] = None,
    ):
        self.type = type
        self.utterance = utterance
        self.reply = reply
        self.text = text
        self.by = by
        self.seq = seq
        self.sample_offset = sample_offset
        self.rate = rate
        self.pcm = pcm
        self.mode = mode
        self.reason = reason
        self.heard_text = heard_text
        self.call_id = call_id
        self.name = name
        self.args = args
        self.interrupted = interrupted
        self.eou_ms = eou_ms
        self.ttft_ms = ttft_ms
        self.tts_first_ms = tts_first_ms
        self.v2v_ms = v2v_ms
        self.barge_silence_ms = barge_silence_ms
        self.voice_seconds = voice_seconds
        self.code = code
        self.message = message
        self.seconds_left = seconds_left

    def __repr__(self) -> str:
        fields = []
        for name in self.__slots__:
            value = getattr(self, name)
            if value is None:
                continue
            fields.append(f"{name}=<{len(value)} bytes>" if name == "pcm" else f"{name}={value!r}")
        return f"VoiceEvent({', '.join(fields)})"


__all__ = ["VoiceEvent"]

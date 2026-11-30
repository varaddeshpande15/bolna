"""A per-call ElevenLabs host is dialled only with a per-call key and only when it is an ElevenLabs API host."""

import asyncio
from urllib.parse import urlsplit

import pytest

from bolna.helpers.elevenlabs_host import elevenlabs_api_host
from bolna.providers import SUPPORTED_SYNTHESIZER_MODELS
from bolna.transcriber.elevenlabs_transcriber import ElevenLabsTranscriber

CONFIGURED_HOST = "api.in.residency.elevenlabs.io"
GLOBAL_HOST = "api.elevenlabs.io"
RESIDENCY_HOST = "api.eu.residency.elevenlabs.io"

NOT_ELEVENLABS_HOSTS = [
    "evil.example",
    "api.elevenlabs.io.evil.example",
    "evil.example/api.elevenlabs.io",
    "evilapi.elevenlabs.io",
    "api.elevenlabs.io@evil.example",
    "evil.example@api.elevenlabs.io",
    "api.elevenlabs.io:8443",
    "api.elevenlabs.io/v1",
    "api.elevenlabs.io?x=1",
    "api.elevenlabs.io#x",
    "api.elevenlabs.io.",
    "API.ELEVENLABS.IO",
    "api.evil.example.residency.elevenlabs.io",
    "api..residency.elevenlabs.io",
    "api.in.residency.elevenlabs.io\n",
    " api.elevenlabs.io",
    "https://api.elevenlabs.io",
    "apixelevenlabs.io",
    ["api.elevenlabs.io"],
]


@pytest.fixture(autouse=True)
def configured_host(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_HOST", CONFIGURED_HOST)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "deployment-key")


def _synthesizer(model="eleven_turbo_v2_5", synthesizer_key="k", **kwargs):
    return SUPPORTED_SYNTHESIZER_MODELS["elevenlabs"](
        voice="George",
        voice_id="JBFqnCBsd6RMkjVDRZzb",
        model=model,
        caching=False,
        synthesizer_key=synthesizer_key,
        **kwargs,
    )


def _transcriber_host(transcriber_key="k", **kwargs):
    if transcriber_key is not None:
        kwargs["transcriber_key"] = transcriber_key
    transcriber = ElevenLabsTranscriber(
        telephony_provider="plivo",
        input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
        **kwargs,
    )
    return urlsplit(transcriber.get_elevenlabs_ws_url()).hostname


def _synthesizer_hosts(synth):
    return {urlsplit(synth.ws_url).hostname, urlsplit(synth.api_url).hostname}


@pytest.mark.parametrize("call_host", [GLOBAL_HOST, RESIDENCY_HOST])
def test_a_per_call_elevenlabs_host_wins_over_the_configured_one(call_host):
    assert _synthesizer_hosts(_synthesizer(elevenlabs_host=call_host)) == {call_host}
    assert _transcriber_host(elevenlabs_host=call_host) == call_host


def test_the_dialogue_socket_dials_the_per_call_host():
    synth = _synthesizer(model="eleven_v3", elevenlabs_host=GLOBAL_HOST)
    assert _synthesizer_hosts(synth) == {GLOBAL_HOST}
    assert urlsplit(synth._socket_url("pcm_24000")).hostname == GLOBAL_HOST


@pytest.mark.parametrize("call_host", [None, ""])
def test_without_a_per_call_host_the_configured_one_is_used(call_host):
    assert _synthesizer_hosts(_synthesizer(elevenlabs_host=call_host)) == {CONFIGURED_HOST}
    assert _transcriber_host(elevenlabs_host=call_host) == CONFIGURED_HOST


def test_the_deployment_key_never_follows_a_per_call_host():
    synth = _synthesizer(synthesizer_key=None, elevenlabs_host=GLOBAL_HOST)
    assert _synthesizer_hosts(synth) == {CONFIGURED_HOST}
    assert _transcriber_host(transcriber_key=None, elevenlabs_host=GLOBAL_HOST) == CONFIGURED_HOST


@pytest.mark.parametrize("call_host", NOT_ELEVENLABS_HOSTS)
def test_a_per_call_host_that_is_not_an_elevenlabs_api_host_is_ignored(call_host):
    assert elevenlabs_api_host(call_host, "k") == CONFIGURED_HOST
    assert _synthesizer_hosts(_synthesizer(elevenlabs_host=call_host)) == {CONFIGURED_HOST}
    assert _synthesizer_hosts(_synthesizer(model="eleven_v3", elevenlabs_host=call_host)) == {CONFIGURED_HOST}
    assert _transcriber_host(elevenlabs_host=call_host) == CONFIGURED_HOST


def test_without_a_configured_host_the_global_one_is_used(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_HOST")
    assert elevenlabs_api_host("evil.example", "k") == GLOBAL_HOST
    assert elevenlabs_api_host(None, None) == GLOBAL_HOST


async def test_a_failed_connect_is_reported_as_the_transcriber_connection_error(monkeypatch):
    transcriber = ElevenLabsTranscriber(
        telephony_provider="plivo", input_queue=asyncio.Queue(), output_queue=asyncio.Queue(), transcriber_key="k"
    )

    async def refuse():
        raise ConnectionError("handshake refused")

    async def no_toggle():
        return None

    monkeypatch.setattr(transcriber, "elevenlabs_connect", refuse)
    monkeypatch.setattr(transcriber, "toggle_connection", no_toggle)
    await transcriber.transcribe()
    assert transcriber.connection_error == "handshake refused"

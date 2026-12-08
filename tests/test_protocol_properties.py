"""T-105 : propriétés du parseur sur des entrées locales bornées, exécutées par pytest."""

from io import BytesIO
from pathlib import Path

from hypothesis import given, settings, strategies as st

from p2pinfer.errors import ProtocolError
from p2pinfer.protocol import Compression, DType, Frame, Limits, decode_frame, read_frame

CORPUS = tuple(path.read_bytes() for path in sorted(
    (Path(__file__).resolve().parents[1] / "conformance" / "frames").glob("*.bin")))
LIMITS = Limits(max_frame_bytes=4096, max_control_frame_bytes=2048, max_tensor_bytes=2048)


@st.composite
def corpus_variants(draw):
    data = draw(st.sampled_from(CORPUS))
    start = draw(st.integers(0, len(data)))
    end = draw(st.integers(start, min(start + 16, len(data))))
    replacement = draw(st.binary(max_size=16))
    return data[:start] + replacement + data[end:]


@settings(max_examples=400, deadline=None)
@given(st.one_of(st.binary(max_size=4096), st.sampled_from(CORPUS), corpus_variants()),
       st.frozensets(st.sampled_from(tuple(DType))),
       st.frozensets(st.sampled_from(tuple(Compression))))
def test_parsers_return_frames_or_protocol_errors(data, dtypes, compressions):
    try:
        complete = decode_frame(data, LIMITS, compressions, dtypes)
    except ProtocolError:
        complete = None
    source = BytesIO(data)
    try:
        streamed = read_frame(source.read, LIMITS, compressions, dtypes)
    except ProtocolError:
        assert complete is None
        return
    assert isinstance(streamed, Frame)
    if source.read(1):
        # Le transport peut transporter une deuxième trame, decode_frame en exige une seule.
        assert complete is None
    else:
        assert streamed == complete

from pathlib import Path

from openapi_spec_validator import validate
from openapi_spec_validator.readers import read_from_filename

from p2pinfer.errors import ErrorCode
from p2pinfer.session import SessionState


def test_control_plane_contract():
    path = Path(__file__).resolve().parents[1] / "schemas" / "control-plane.openapi.yaml"
    contract, base_uri = read_from_filename(str(path))
    validate(contract, base_uri=base_uri)
    assert contract["security"] == [{"networkCertificate": []}]
    assert contract["components"]["securitySchemes"]["networkCertificate"]["type"] == "mutualTLS"
    schemas = contract["components"]["schemas"]
    assert set(schemas["Session"]["properties"]["state"]["enum"]) == {s.value for s in SessionState}
    assert set(schemas["Error"]["properties"]["code"]["enum"]) == {e.value for e in ErrorCode}
    for path in contract["paths"].values():
        for method, operation in path.items():
            if method == "parameters":
                continue
            assert "429" in operation["responses"]
            if method == "post":
                assert {"$ref": "#/components/parameters/IdempotencyKey"} in operation["parameters"]

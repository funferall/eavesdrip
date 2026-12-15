"""Check both distributed views with the pinned, bundled CityJSON 2.0.1 schema."""

import argparse, hashlib, json
from pathlib import Path


def validate(folder, schema):
    import fastjsonschema

    s = schema.read_bytes()
    if (
        hashlib.sha256(s).hexdigest()
        != "2c562421af9c91da716e55551e1581c3a192430e2556e66d077a1e2ad1cb804a"
    ):
        raise ValueError("Expected the unmodified 2.0.1 cityjson.min.schema.json")
    check = fastjsonschema.compile(json.loads(s))
    for layer in ["parents", "pieces"]:
        p = folder / (layer + ".city.json")
        data = json.loads(p.read_bytes())
        check(data)
        print(p, len(data["CityObjects"]), "objects passed schema validation")
        del data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("schema", type=Path)
    validate(**vars(p.parse_args()))

import argparse
from common import HEAD, ROOT, paths, read, save


def main():
    parser = argparse.ArgumentParser(description="Validate per-experiment results and write a headline-only table.")
    parser.add_argument("--output",type=str,help="Override the configured result root")
    args = parser.parse_args()
    from pathlib import Path
    from jsonschema import Draft202012Validator
    out = Path(args.output) if args.output else paths()["output"]
    schema = Draft202012Validator(read(ROOT/"results_schema.json"))
    lines = ["|experiment|status|"+"|".join(HEAD)+"|","|"+"---|"*(2+len(HEAD))]
    rows = []
    for name in ("exp1","exp2","exp3"):
        result = read(out/name/"result.json")
        schema.validate(result)
        if result["experiment"]!=name or result["status"]!="done" or result["failures"]:
            raise ValueError(f"Incomplete experiment: {name}")
        rows.append(dict(experiment=name,status=result["status"],**result["headline"]))
        values = ["—" if result["headline"][k] is None else f"{result['headline'][k]:.1%}" for k in HEAD]
        lines.append("|"+"|".join([name,result["status"],*values])+"|")
    save(out/"headline.json",rows)
    (out/"headline.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

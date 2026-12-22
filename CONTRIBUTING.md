# Contributing

Thanks for helping with lvw-svg.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

## Check your change

```sh
bash -n run.sh
python -m compileall -q *.py
```

The `check.yml` workflow lists the rest.

## Good to know

- Do not commit model weights, datasets, caches or `.env` files. The weights live on Hugging Face.
- Generated SVG files must not contain scripts, event handlers or outside links.
- Keep a pull request to one change and say why you made it.

# Runpod Testing

## Install dependencies and activate the virtualenv

```bash
uv sync --frozen
source .venv/bin/activate
```

## Add Runpod credentials to .env

Copy the `.env.example` file to '.env' as
follows:

```bash
cd tests
cp .env.example .env
```

Edit the .env file and add your RunPod API key to
`RUNPOD_API_KEY` and your endpoint ID to
`RUNPOD_ENDPOINT_ID`.  Without these credentials,
the tests will attempt to run locally instead of
on RunPod.

## Run test scripts

Once the dependencies are installed, the virtualenv activated,
and the credentials added to the .env
file, you can run a script, for example:

```bash
python upscale.py
```

You obviously need to edit the payload within the
script to achieve the desired results.

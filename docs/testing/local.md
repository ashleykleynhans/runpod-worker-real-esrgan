# Local Testing

## Install dependencies and activate the virtualenv

```bash
uv sync --frozen
source .venv/bin/activate
```

## Start the local server in a terminal

```bash
python3 -u handler.py --rp_serve_api --rp_api_port 8000 --rp_api_host 0.0.0.0
````

## Remove credentials from .env

If you have added your `RUNPOD_API_KEY` and
`RUNPOD_ENDPOINT_ID` to the `.env` file within
the `examples` directory, you should first comment them
out before attempting to test locally. If
the .env file exists and the values are provided,
the examples will attempt to send the requests to
your RunPod endpoint instead of running locally.

## Run example scripts

Once the dependencies are installed, the virtualenv activated,
and the credentials removed from the `.env`
file, you can change directory to the `examples` directory
and run a script, for example:

```bash
cd examples
python upscale.py
```

You obviously need to edit the payload within the
script to achieve the desired results.

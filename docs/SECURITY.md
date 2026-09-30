# Security

## API keys

Never share API keys in chat, email or messages, commit them to git (even in private repos), include them in screenshots, or hardcode them in source.

Do store them in `.env` (already in `.gitignore`), use environment variables for secrets, revoke compromised keys at once, and rotate keys regularly.

## Setting up your key

1. Go to [platform.openai.com/api-keys](https://platform.openai.com/api-keys), delete any compromised keys and create a new one.
2. Add it to `.env`, with no spaces and no quotes:

   ```bash
   nano .env
   OPENAI_API_KEY=sk-proj-your-actual-key-here
   ```

3. Check `.env` is ignored:

   ```bash
   grep "^\.env$" .gitignore   # should print: .env
   ```

4. Before committing, run `git status`. `.env` should be untracked or not listed, never under "Changes to be committed".

## How the key is loaded

`scripts/extract_features.py` loads `.env` automatically:

```python
from dotenv import load_dotenv
load_dotenv()  # Loads .env file

api_key = os.getenv("OPENAI_API_KEY")  # Reads from .env
```

## If you exposed a key

1. Revoke it now at [platform.openai.com/api-keys](https://platform.openai.com/api-keys).
2. Create a new key.
3. Put the new key in `.env`.
4. Check git history. If the key was ever committed, treat it as permanently compromised.
5. Rotate any other keys that might have been exposed.

## Good practice

- Keep `.env` on your local machine only.
- Use different keys for development, staging and production.
- Set spending limits on keys and monitor usage.
- Use read-only keys where possible.
- Turn on MFA for your OpenAI account.

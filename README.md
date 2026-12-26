# German B2 Vocabulary Agent

Sends you one German B2 word or expression on Telegram every 30 minutes, 20 per day, between
08:00 and 17:30 (Europe/Berlin). Vocabulary is chosen and written by a free LLM on OpenRouter,
validated, de-duplicated by lemma and queued in SQLite. No interaction is needed after start.

```
🇩🇪 dennoch

Meaning: Nevertheless / Nonetheless

Example: Es war schwierig. Dennoch haben wir es geschafft.

Translation: It was difficult. Nevertheless, we managed it.

Grammar: When dennoch is in first position, the finite verb comes next.
```

## Setup

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env    # then fill in the values below
```

| Variable | What to put there |
|---|---|
| `TELEGRAM_BOT_TOKEN` | Token from @BotFather (an existing bot is fine; this app only sends) |
| `TELEGRAM_CHAT_ID` | Your chat id. For a private chat with the bot it equals your Telegram user id. Send the bot a message first so it is allowed to write to you. |
| `LLM_API_KEY` | OpenRouter key (`sk-or-v1-...`) from https://openrouter.ai/keys |
| `LLM_MODEL` | A free OpenRouter model id (must end in `:free`) |
| `LLM_FALLBACK_MODELS` | Optional, comma-separated free models tried in order when `LLM_MODEL` fails |

All other settings have sensible defaults; see `.env.example`.

## Model choice

Free OpenRouter models are often rate-limited upstream (HTTP 429, "temporarily rate-limited
upstream") or degraded (HTTP 400 "Provider returned error"). So the app uses a primary model
plus a free-only fallback list. The current defaults come from a live test on 19 Dec 2026:
one tiny German prompt per free model.

| Order | Model | Result of the test |
|---|---|---|
| `LLM_MODEL` | `nvidia/nemotron-3.5-super-vl:free` | Answered in 3 s with a correct B2 word and sentence; supports structured outputs |
| fallback 1 | `google/gemma-4-31b-it:free` | Very good German, but 429 (shared upstream pool) at the time |
| fallback 2 | `z-ai/glm-5.3:free` | Good German, structured outputs, but 429 at the time |
| fallback 3 | `recursive/flint-v1.1:free` | Answered correctly, but slow (about 20–35 s, reasoning model) |
| fallback 4 | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | Answered, but simpler German |

Not used: `nvidia/nemotron-3-ultra-550b-a55b:free` (400, provider degraded),
`prime-intellect/intellect-4:free` and `google/gemma-4-26b-a4b-it:free` (429),
`nvidia/nemotron-3.5-lightning:free` (spent its whole budget reasoning, empty answer),
`liquid/lfm-3-1.7b:free` (too small, ignored the instructions), and the
`scaledown/toolcall*` models (tool calls only).

The list changes often. `uv run vocab-agent test-llm` checks every model in the chain once.
To see all free models:

```bash
curl -s https://openrouter.ai/api/v1/models | python -c "import json,sys;[print(m['id']) for m in json.load(sys.stdin)['data'] if m['id'].endswith(':free')]"
```

### How fallback works

- Each request names exactly one model. The fallback happens in this app, one model after
  another. It never uses OpenRouter's `models` array, `openrouter/auto` or `~` alias models.
- The primary model gets up to 4 attempts, each fallback model up to 2. The app moves to the
  next model after 429, 5xx, timeouts, provider errors (400), "model not found" (404) or
  repeated malformed JSON. A refused key (401/402/403) stops immediately, because every model
  uses the same key.
- One request is cut off after `LLM_TIMEOUT_SECONDS` (150 s), even if OpenRouter keeps the
  connection alive, and a model that hangs is not retried. One generation call is capped at
  5 minutes across all models. If every model fails, delivery
  continues from the queue and the refill is tried again on a later run.
- The log line `Model <id> generated N valid items` says which model produced each batch, and
  the model is stored with every item (`llm_model` column, also in the CSV export).

### Free-only guard

- The app refuses to start if `LLM_MODEL` or any entry in `LLM_FALLBACK_MODELS` does not end in
  `:free`, unless `ALLOW_PAID_MODELS=true`.
- `~` alias models are always refused, even with `ALLOW_PAID_MODELS=true`.
- The model list never changes at runtime.

## Commands

Run with `uv run vocab-agent <command>`:

| Command | Purpose |
|---|---|
| `start` | Start the service (runs until stopped). Sends immediately if inside the window, then every 30 min. |
| `tick [--checkpoint CMD]` | One run: send at most one item if due (window, daily limit, 25-min gap), then exit. Used by GitHub Actions. |
| `send-now` | Send the next queued item now. Counts toward today's limit. |
| `today` | Show today's delivery count, e.g. `7/20` |
| `next` | Show the next scheduled notification and whether the service is running |
| `queue` | Queue statistics (pending, delivered, failed/uncertain, by category) |
| `generate [--batches N]` | Generate vocabulary into the queue now |
| `test-llm` | Test OpenRouter: key is valid, model exists and is free, one tiny request |
| `export [-o file.csv]` | Export full history to CSV |

Global options: `--env PATH` (alternative .env), `-v` (debug logging).

### Running in the background (Windows)

```powershell
Start-Process -WindowStyle Hidden -FilePath uv -ArgumentList "run","vocab-agent","start" -WorkingDirectory "<project folder>"
```

To start automatically at logon, create a Task Scheduler task with trigger "At log on" and
action `uv run vocab-agent start` (start in: the project folder). Only one instance can run
at a time (lock file `data/vocabulary.lock`), so a second start exits harmlessly.

Logs: `data/vocab_agent.log` (rotated). Stop the service with Ctrl+C, or end the process.

## Running on GitHub Actions (no computer needed)

The workflow [.github/workflows/deliver.yml](.github/workflows/deliver.yml) runs
`vocab-agent tick` on GitHub's servers every 15 minutes. Each run sends at most one item and
then exits. The database `data/vocabulary.db` is committed back to the repo after each change,
so the queue and history survive between runs.

> **One sender only.** Run *either* GitHub Actions *or* a local `vocab-agent start`, never
> both. They would each keep their own database and send different words on their own
> schedules. To switch to local, disable the workflow first, then `git pull` to get the
> latest `data/vocabulary.db`.

### Setup

1. Push this repo to GitHub (the default branch must be `main`).
2. Add three repository secrets: **Settings → Secrets and variables → Actions → Secrets → New
   repository secret**:
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`
   - `LLM_API_KEY` (OpenRouter, `sk-or-v1-...`)
3. Optional: override the defaults under **Settings → Secrets and variables → Actions →
   Variables**: `LLM_MODEL`, `LLM_FALLBACK_MODELS`, `DAILY_START_TIME`, `DAILY_END_TIME`,
   `DAILY_WORD_LIMIT`, `REVIEW_END_TIME`, `REVIEW_INTERVAL_MINUTES`. Without variables, the
   workflow uses the model chain from [Model choice](#model-choice), new words 08:00–14:10,
   20 per day, and repeats every 15 minutes until 00:00. If you set `LLM_MODEL` as a variable
   earlier, update or delete it, otherwise it overrides the new default.
4. Check **Settings → Actions → General → Workflow permissions** allows "Read and write
   permissions". The workflow also requests `contents: write` itself.

With the GitHub CLI you can set the secrets without them appearing anywhere:
`gh secret set TELEGRAM_BOT_TOKEN` (it prompts for the value).

### Manual run, logs, pausing

- **Start / restart:** Actions tab → "Deliver vocabulary" → **Run workflow**. Normally not
  needed: the chain restarts itself, and pushing a change to the workflow starts it too.
- **Logs:** Actions tab → the running (yellow) run → job `tick` → step "Deliver every 15
  minutes…". Each tick is a collapsible group ending in `SENT: <word> (Telegram message N)`,
  `SKIPPED: <reason>` or `ERROR: ...`.
- **Pause:** first **⋯ → Disable workflow** on "Deliver vocabulary" (stops new runs, including
  the chain), then cancel the running run. Re-enable and click **Run workflow** to resume.
- A run ends red only if a tick hit a real error (missing secrets, paid model, bad key,
  Telegram failure) or the next run could not be started. Skips are normal.

### Schedule

GitHub's `schedule` trigger is best effort: in practice runs came hours late or not at all.
So the workflow does not rely on it. One run is a long loop
([delivery-loop.sh](.github/scripts/delivery-loop.sh)): it runs `tick` at :07, :22, :37 and
:52 (UTC minutes, the same in Berlin) for about 5 h 20 min, then starts the next run itself
(`workflow_dispatch`, allowed with the built-in token). It never ends early, even if ticks
fail, so a broken setup can never turn into a fast loop of failing runs.

The chain is restarted if it ever breaks: by a backup cron every 3 hours (`41 */3 * * *`), by
any push that changes the workflow, or by **Run workflow**. The concurrency group keeps
exactly one loop running; extra starts wait and only the newest waiting run is kept.

The app filters the ticks itself:

| Berlin time | What is sent |
|---|---|
| 08:00 – 14:10 (`DAILY_START_TIME`–`DAILY_END_TIME`) | A **new word** every 30 minutes (at least 25 minutes apart) until `DAILY_WORD_LIMIT` (13) is reached: 08:07, 08:37, … 14:07 |
| After the 13th word (or after 14:10) until 00:00 (`REVIEW_END_TIME`) | A **repeat** of one of today's words every 15 minutes (`REVIEW_INTERVAL_MINUTES`): 14:22, 14:37, … 23:52 |

Repeats are marked "🔁 Wiederholung". They go through today's words, least repeated first,
so all 20 come back once (about 25 repeats per evening) before any comes back twice. Repeats
never count toward the daily limit and never use the queue. On a day without new words,
repeats use the words of the last 7 days. Set `REVIEW_END_TIME` empty to turn repeats off.

Between two runs there is a gap of a minute or two (runner start, install). A tick that
falls into it is picked up by the first tick of the next run, so at worst one message is
a few minutes late.

### Your own word list (sent first)

[data/special_words.json](data/special_words.json) holds your own exam vocabulary (109 words
from your B1–B2 deck, each with meaning, example, translation and grammar). While any of them
are still unsent:

- they come **before** AI-generated words: `priority: 2` (revision priorities) first, then
  `priority: 1`, in file order;
- **2 words every 15 minutes** (`SPECIAL_WORDS_PER_TICK`), up to **40 per day**
  (`SPECIAL_DAILY_LIMIT`), then the evening repeats of today's words;
- each message starts with "⭐ Dein Prüfungswort · n/109".

The list takes about three days. Afterwards it is back to normal: 20 AI words a day, one every
30 minutes. To add words, append entries to the file and push; the next run imports only new
words (a word already delivered is not queued again).

### English → German vocabulary hacks (hourly packs)

Next to the words above, the bot sends one **pack of 10 words every hour** from 08:07
until midnight (`PATTERN_END_TIME=00:00`; last pack 23:07): 16 packs = 160 words a day,
about 3,000 words in under three weeks. Each
pack follows one English → German pattern, for example `-ity → -ität`, `-tion → -tion`,
`-ic → -isch`, `th → d`, prefixes like `ver-`/`ent-`, suffixes like `-ung`/`-keit`, and false
friends. Each entry reads `English → die German`, then one German sentence and its English
translation underneath.

- The patterns and their rounds are in [patterns.py](src/vocab_agent/patterns.py) (62
  patterns, room for about 3,000 words). They rotate, so every hour brings a different one.
- Words come from the free model chain with strict rules (no invented words, standard German,
  B1–B2, articles). Where a pattern has a reliable spelling rule, words that break it are
  rejected in code (e.g. *security → Sicherheit* never appears under `-ity → -ität`).
- Only everyday words. The model must name the word Germans normally say ("everyday"); if
  that is a different word (*evidence → Evidenz*, but Germans say *Beweis*), the word is
  dropped. Each word must also be common in real German text: its frequency from the free,
  offline [wordfreq](https://pypi.org/project/wordfreq/) data must be at least
  `PATTERN_MIN_ZIPF=3.5` (about 3 uses per million words), which drops words like *Violinist*,
  *Fraktur* or *Evidenz*.
- Words come first from the researched word bank
  [data/pattern_bank.txt](data/pattern_bank.txt) (one line per word: `pattern | english |
  german | meaning | sentence | translation`), so packs go out on time without waiting for the
  free models. Bank words get the same checks as generated ones. Edit the file to add words;
  the bot queues new lines on its next tick. When the bank runs out, the free models take
  over, keeping 3 packs ready ahead.
- Every pack has exactly 10 words (`PATTERN_PACK_SIZE`). When a pattern has fewer good
  everyday words left, the pack is filled up from the next pattern, each under its own
  heading. A pack is never sent short: it waits until 10 words are ready.
- No word repeats across packs or with your other vocabulary. A pattern that runs out of new
  words is skipped from then on.
- The next pack is prepared in the background, so a slow free model does not delay the hour.
- `PATTERN_PACK_SIZE=0` turns packs off; `PATTERN_PACK_INTERVAL_MINUTES` changes the rhythm.
- The latest 10 pack words are also in `data/widget.json` under `"patterns"`.

### Pronunciation

After every word (and every repeat) the bot sends a short **voice note** as a reply: the word,
with its article for nouns, then the example sentence, read a little slower than normal. It
is made on the GitHub runner by [Piper](https://github.com/OHF-Voice/piper1-gpl), a free
offline voice (German "thorsten"); no paid service and no API key. The model (~60 MB) is
downloaded once and cached. If audio fails for any reason, the word is still sent as text.

### How state stays consistent

`tick` uses a write-ahead claim. Before calling Telegram it marks the item `sending`, stamps
the time, and commits and pushes the database (`--checkpoint`). If that push fails, nothing
is sent. After Telegram confirms, the item becomes `delivered` and the database is pushed
again. If this second push fails, the next run checks out the `sending` state, marks the item
`uncertain` (never resent), and counts it for the 25-minute gap. A lost push can therefore
never cause a duplicate word or a burst. The worst case is one item recorded as `uncertain`
that you did receive.

Each delivery adds two small commits (`chore: claim vocabulary item`,
`chore: update vocabulary state`) by `github-actions[bot]`. Runs that send nothing don't commit.
A repeat adds one commit (no write-ahead claim: in the worst case a lost push means one word is
repeated twice). That is about 65 bot commits per day.

**Actions minutes:** the loop keeps one runner busy around the clock (about 4–5 runs a day).
That costs nothing in a **public** repo, where minutes are unlimited. A private repo on the free
plan gets 2,000 minutes a month, which this would use up in under two days, so keep the repo
public or run the app locally with `vocab-agent start` instead.

**Public repos:** the database, word history and Actions logs are visible to anyone. Secrets
stay masked. GitHub may disable scheduled workflows in repos with no activity for 60 days;
the bot's commits normally count as activity, but re-enable the workflow if it ever stops.

## How it works

- **Queue**: items are generated in batches of `LLM_BATCH_SIZE` (6; free models need about 10 s per item, and one request may take at most `LLM_TIMEOUT_SECONDS`, 150 s) and kept at least two
  days ahead (40 items). A refill check runs every 20 minutes and after deliveries, with at
  most 3 requests per refill to stay within free-tier limits.
- **Generation**: the prompt asks for a mix of nouns, verbs, adjectives, adverbs, connectors,
  verbs with prepositions, Nomen-Verb-Verbindungen, collocations and idioms. It rotates topics
  and sends the 400 most recent lemmas to avoid.
- **Structured output**: tries a strict JSON schema first, then JSON mode, then a JSON-only
  prompt. It remembers which mode works. Every item is validated with Pydantic: required
  fields, CEFR level, noun article, complete example sentence, translation different from the
  example. Invalid items are discarded and logged.
- **Duplicates**: lemmas are normalized (lowercase, articles, `sich`, plural notes removed).
  An item is rejected if its lemma was ever queued or delivered.
- **Rate limits**: on HTTP 429 it honours `Retry-After` (up to 120 s, otherwise it gives up
  until the next refill). Timeouts, 5xx and malformed JSON get exponential backoff with
  jitter, 4 attempts at most.
- **Scheduling**: next slot = max(now, window start, last delivery + 30 min). After downtime
  it sends at most one message immediately, then continues every 30 minutes. Missed slots are
  skipped, never caught up. Days are counted in local time, so DST is handled. The schedule
  is derived from the database, so it survives restarts.
- **Delivery safety**: an item is claimed before sending and marked delivered only after
  Telegram returns a message id. If it is unclear whether a message arrived (e.g. a read
  timeout or a crash mid-send), the item is marked `uncertain` and never resent. Connection
  failures leave it queued and retry in 5 minutes.
- **Credentials**: never printed. Secrets are `SecretStr`, a log filter redacts them, and
  `httpx` request logging (which would include the bot token in URLs) is silenced.

## Development

```bash
uv run pytest        # all external services are mocked
uv run ruff check src tests
```

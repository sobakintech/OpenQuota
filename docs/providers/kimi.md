# Kimi

OpenQuota tracks the Session (rolling five-hour) and Weekly quotas of a Kimi Code membership, or
the prepaid balance of a Moonshot platform API key.

## What it tracks

| Metric  | Meaning                                                  |
| ------- | -------------------------------------------------------- |
| Session | Kimi Code usage remaining in the rolling 5-hour window   |
| Weekly  | Kimi Code usage remaining in the rolling 7-day window    |
| Balance | Available Moonshot platform balance (pay-as-you-go keys) |

Only the metrics that apply to the configured key are shown.

## Setup

Create a Kimi Code API key in the [Kimi Code Console](https://www.kimi.com/code/console), or a
Moonshot platform key in the [Moonshot Console](https://platform.moonshot.ai/console), then add it
in **Customize** in OpenQuota. Saved keys are stored in the operating system's credential store.
OpenQuota also checks `KIMI_API_KEY` and `~/.config/openquota/kimi.json`; a key saved in the app
takes priority.

OpenQuota first tries the Kimi Code endpoint, `https://api.kimi.com/coding/v1`. When Kimi Code
rejects the key, it reads the balance from the global Moonshot platform,
`https://api.moonshot.ai/v1`, instead.

## Troubleshooting

- **Add an API key** — add a Kimi Code or Moonshot platform key in Customize or provide it through a
  supported external source.
- **API key invalid** — neither Kimi Code nor the Moonshot platform accepted the key. Verify it in the
  [Kimi Code Console](https://www.kimi.com/code/console) or the
  [Moonshot Console](https://platform.moonshot.ai/console).
- **Usage unavailable** — check the connection and refresh again.

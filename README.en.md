# Opus Sound Layer

**Sync effects to video, mix speech with music and review the finished track.**

Codex · 2026.12.24 · [Русский](README.md)

[Features](#features) · [Install](#install) · [Commands](#commands) · [FAQ](#faq)

<a name="features"></a>

## What it does

```text
$opus-sound-layer Check clicks against the screen recording and flag background sound masking speech.
```

Timestamps and suggested corrections.

## Why use it

After a pause is trimmed, a click may precede the action. A shared timeline keeps accents on the right frames. Listening to the final file catches problems missed on isolated tracks.

## How it works

1. Mark events on the edit timeline.
2. Select permitted recordings and balance levels.
3. Review key moments after export.

<a name="install"></a>

## Installation

Paste into Codex:

```text
Install the Codex skill from https://github.com/NGerasimoB/opus-sound-layer, branch main.
Copy the root contents including resources, excluding .git, to $CODEX_HOME/skills/opus-sound-layer/
(normally ~/.codex/skills/opus-sound-layer/). Preserve local edits.
Check dependencies and skill discovery without running production tasks.
```

<details>
<summary><strong>Requirements</strong></summary>

Windows, Python 3, FFmpeg and FFprobe. Mixing needs numpy, scipy, soundfile and pyloudnorm. Plots also use matplotlib. Set SOUND_KIT for a local library.

</details>

<details>
<summary><strong>Manual setup</strong></summary>

Download and extract the [ZIP](https://github.com/NGerasimoB/opus-sound-layer/archive/refs/heads/main.zip) or run:

```sh
git clone --depth 1 https://github.com/NGerasimoB/opus-sound-layer.git
```

Copy the extracted contents without `.git` to `$CODEX_HOME/skills/opus-sound-layer/`. Defaults: `~/.codex` or `%USERPROFILE%\.codex` on Windows. Check this path: `skills/opus-sound-layer/SKILL.md`.

</details>

<details>
<summary><strong>Verification, updates and removal</strong></summary>

In a new chat type `$opus-sound-layer` and check the skill picker. Save local edits and replace only this skill folder to update. To uninstall, remove it and start a new chat.

</details>

<a name="commands"></a>

## Commands

| Prompt | Result |
| :--- | :--- |
| `$opus-sound-layer Check only speech and background levels` | Mix balance notes |
| `$opus-sound-layer Mix the supplied stems without new music` | A mix from supplied material |

<a name="faq"></a>

## FAQ

<details>
<summary><strong>Are the recordings bundled?</strong></summary>

The catalog is included. Audio files are separate.

</details>

<details>
<summary><strong>Can I retain speech without music?</strong></summary>

Yes. Specify that and list the permitted effects.

</details>

<details>
<summary><strong>Change history</strong></summary>

2026.12.24 · First publication of this package.

</details>

<details>
<summary><strong>Technical documentation</strong></summary>

- [SKILL.md](SKILL.md)
- [scripts](scripts)

</details>

<details>
<summary><strong>License and sources</strong></summary>

Bodila51 · [MIT](LICENSE) · [Source](https://github.com/Bodila51/opus-sound-layer)

</details>

---

Packaged by [NGerasimoB](https://github.com/NGerasimoB) · [Skill catalog](https://github.com/NGerasimoB)

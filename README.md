# Opus Sound Layer

**Синхронизация эффектов с видео, сведение голоса с музыкой и проверка готовой дорожки.**

Codex · 2026.12.24 · [English](README.en.md)

[Возможности](#features) · [Установка](#install) · [Команды](#commands) · [FAQ](#faq)

<a name="features"></a>

## Что делает навык

```text
$opus-sound-layer Сверь щелчки с нажатиями в записи экрана. Отметь места, где фон перекрывает речь.
```

Таймкоды проблем и объяснение, что поправить.

## Зачем это нужно

После сокращения паузы клик может прозвучать раньше нажатия. Общая шкала времени помогает вернуть акценты на нужные кадры, а проверка итогового файла выявляет проблемы, которых не было на отдельных дорожках.

## Как это работает

1. Отметь события на монтажной шкале.
2. Подбери разрешённые записи и выровняй громкость.
3. Прослушай ключевые места после экспорта.

<a name="install"></a>

## Установка

Скопируй в Codex:

```text
Установи в Codex навык из https://github.com/NGerasimoB/opus-sound-layer, ветка main.
Перенеси содержимое корня с ресурсами, без .git, в $CODEX_HOME/skills/opus-sound-layer/
(обычно ~/.codex/skills/opus-sound-layer/). Сохрани локальные правки.
Проверь зависимости и доступность навыка. Не запускай рабочие задачи.
```

<details>
<summary><strong>Системные требования</strong></summary>

Windows, Python 3, FFmpeg и FFprobe. Для сведения нужны numpy, scipy, soundfile и pyloudnorm, для графиков дополнительно matplotlib. Для локальной библиотеки укажи SOUND_KIT.

</details>

<details>
<summary><strong>Ручная установка</strong></summary>

Скачай и распакуй [ZIP](https://github.com/NGerasimoB/opus-sound-layer/archive/refs/heads/main.zip) или выполни:

```sh
git clone --depth 1 https://github.com/NGerasimoB/opus-sound-layer.git
```

Скопируй содержимое распакованной папки без `.git` в `$CODEX_HOME/skills/opus-sound-layer/`. Обычный каталог Codex: `~/.codex`, на Windows `%USERPROFILE%\.codex`. Проверь путь: `skills/opus-sound-layer/SKILL.md`.

</details>

<details>
<summary><strong>Проверка, обновление и удаление</strong></summary>

В новом чате набери `$opus-sound-layer` и проверь, что навык появился в списке. Для обновления сохрани свои изменения и замени только папку навыка свежей копией. Для удаления убери эту папку и открой новый чат.

</details>

<a name="commands"></a>

## Готовые команды

| Запрос | Результат |
| :--- | :--- |
| `$opus-sound-layer Проверь только громкость речи и фона` | Замечания по балансу |
| `$opus-sound-layer Сведи эти дорожки без новой музыки` | Микс из предоставленных материалов |

<a name="faq"></a>

## FAQ

<details>
<summary><strong>В комплекте есть библиотека звуков?</strong></summary>

В репозитории есть каталог. Сами аудиозаписи хранятся отдельно.

</details>

<details>
<summary><strong>Можно сохранить голос без музыки?</strong></summary>

Да. Укажи это в задании и перечисли допустимые эффекты.

</details>

<details>
<summary><strong>История изменений</strong></summary>

2026.12.24 · Первая публикация этой сборки.

</details>

<details>
<summary><strong>Техническая документация</strong></summary>

- [SKILL.md](SKILL.md)
- [scripts](scripts)

</details>

<details>
<summary><strong>Лицензия и источники</strong></summary>

Bodila51 · [MIT](LICENSE) · [Source](https://github.com/Bodila51/opus-sound-layer)

</details>

---

Подготовка сборки: [NGerasimoB](https://github.com/NGerasimoB) · [Каталог навыков](https://github.com/NGerasimoB)

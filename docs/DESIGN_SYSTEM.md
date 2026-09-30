# Decant design system

A short reference for the design tokens behind Decant's UI. It isn't exhaustive; it's one place that explains the choices and tradeoffs, so the CSS in `src/decant/ui/styles.py` and the Plotly theming in `src/decant/ui/components.py` don't drift apart.

If you touch colour, type, spacing or shadow anywhere in the codebase, this is the source of truth. The tokens live in four coordinated places:

| Where | For |
|---|---|
| CSS variables at the top of `_GLOBAL_STYLES` in `src/decant/ui/styles.py` | HTML and Streamlit |
| Streamlit theme config in `.streamlit/config.toml` | Widget defaults, portal layers, initial font loading |
| The `_THEME` dict in `src/decant/ui/components.py` | Plotly charts, which can't read CSS variables |
| `UIConstants.WINE_COLORS_CHART` in `src/decant/constants.py` | Per-wine-category chart traces |

The CSS variables and Plotly's `_THEME` are kept in sync by hand. The per-category chart palette is defined once in `UIConstants.WINE_COLORS_CHART` and imported by `components.py`, so don't repeat those colours inside chart functions. Streamlit's widget renderer also reads `.streamlit/config.toml`, which must use the same body and heading fonts as the CSS.

## The theme in one sentence

An editorial cellar palette: ivory page, parchment panels, bordeaux primary, mineral green secondary, near-ink text. Newsreader is only for the Decant masthead. Inter handles headings, controls, cards, metadata, helper text, dense values and charts. The references are modern wine magazines, restrained cellar labels and the quieter side of gallery publishing: crisp rules, generous whitespace, no glow. Saturated colours are limited to Plotly's wine-category traces, feature bars and small card accents, where recognising the colour matters more than restraint.

## Colours

### Surfaces

| Token | Hex | Use |
|---|---|---|
| `--bg-primary` | `#F6F3EC` | Page background. Ivory, warm but cleaner than cream. |
| `--bg-secondary` | `#ECE6DA` | A half step deeper: tab nav, sidebar, gallery image placeholders. The surface behind cards. |
| `--card-bg` | `#FFFCF6` | Parchment white for raised surfaces: wine cards, info panels, the inside of expanders. |
| `--card-border` | `#D8D0C2` | A printed hairline that separates a card from the page without competing with content. |

### Accents

| Token | Hex | Use |
|---|---|---|
| `--terracotta` | `#8A1F3D` | Primary accent. The name is historical; the colour is bordeaux. Buttons, active tab underline, focus rings. |
| `--terracotta-dark` | `#66162E` | Hover and active state of bordeaux surfaces. |
| `--terracotta-soft` | `#F1DCE1` | A quiet bordeaux tint. Hover background on neutral controls. |
| `--olive` | `#55614B` | Secondary accent, used sparingly: a second chart series and the signed-in pill. |
| `--olive-soft` | `#E2E7D8` | Mineral green tint. Background of soft notification chips. |
| `--wine` | `#7A1730` | Deep red for verdicts, the "liked" badge and red-wine chart traces. |
| `--wine-fill` | `rgba(122, 23, 48, 0.18)` | The same red as a translucent fill, for chart areas under a trace. |
| `--gold` | `#B89A4D` | White-wine feature bars and placeholder accents. |
| `--rose` | `#C77683` | Rosé feature bars and placeholder accents. |
| `--orange` | `#B86A3C` | Orange-wine feature bars and placeholder accents. |

### Text

| Token | Hex | Use |
|---|---|---|
| `--text-primary` | `#211A16` | Near-ink: body text, headings, headline numbers. Softer than pure black. |
| `--text-secondary` | `#5B544B` | Lighter brown for captions, subtitles and secondary metadata. Still readable as body. |
| `--text-muted` | `#7F7568` | Tertiary info: timestamps, placeholder hints, things the eye should skip. |
| `--text-on-accent` | `#FFFCF6` | Parchment text on bordeaux, mineral or wine backgrounds. |

### Which accent when

- Bordeaux (`--terracotta`) is the call to action. Anything the user is meant to do is bordeaux.
- Mineral green (`--olive`) means "this is happening", not "do this": status pills, secondary chart series.
- Wine means "a wine the user likes": verdict labels, the heart icon, the primary radar trace.

If two of these compete for attention in the same view, get a design review. They're meant for different layers.

## Typography

| Token | Stack | Use |
|---|---|---|
| `--font-display` | Newsreader, Georgia, Times New Roman, serif | The Decant masthead only. |
| `--font-body` | Inter, system-ui, -apple-system, sans-serif | Everything else: tabs, h3/h4 labels, body text, inputs, chart titles and labels. |

Two fonts are worth it for the editorial direction: a wine magazine can have a distinctive masthead without making every label decorative. If you want a third font, push back hard.

Fonts load through a Google Fonts `<link>` emitted by `_FONT_LINKS`, before `_GLOBAL_STYLES`. Don't use `@import` inside the style block.

### Type roles

| Role | Font | Weight | Size | Use |
|---|---|---:|---|---|
| Page title | Newsreader | 700 | `5.8rem` desktop, `3.1rem` mobile | `Decant` masthead |
| Section title | Inter | 700 | Streamlit `h2` default | Main tab titles |
| Subsection title | Inter | 700 | `1.5rem` | Section blocks inside tabs |
| Sub-subsection title | Inter | 700 | `1.25rem` | Nested technical sections |
| Big metric value | Inter | 700 | `2.05rem` | Scores, prices, palate percentages |
| Body text | Inter | 400 | `1rem` | Paragraphs, lists, normal Markdown |
| Body bold | Inter | 700 | `1rem` | Markdown bold inside body text |
| Card title | Inter | 700 | `1.02rem` | Wine card names in the gallery |
| Metric label | Inter | 600 | `0.8rem` | Uppercase metric labels |
| Caption/subtitle | Inter | 400 | `0.85rem` | Captions and secondary metadata |
| Button text | Inter | 600 | `1rem` | Buttons and download buttons |
| Input text | Inter | 400 | `1rem` | Form inputs |

Everything is upright. No italic Markdown, `<em>` or `font-style: italic`.

No emoji in Markdown headings, tab labels, metric labels or chart labels. If you need an icon, render it separately as an inline icon or badge so it stays out of the type hierarchy.

Streamlit widgets need both config and explicit typography selectors. `.streamlit/config.toml` sets `theme.font` and `theme.headingFont` to Inter so Streamlit and BaseWeb start from the right family. `_GLOBAL_STYLES` still targets tabs, filters, selectboxes, radio labels, helper text, file uploaders, expanders, alerts and buttons, because they use generated nested markup. Don't rely on `body { font-family: ... }` inheritance for these; keep the widget typography block in step with any new widget type.

Never use blanket selectors like `body span`, `body div`, `[role="button"] *` or widget-wide `*` descendants for typography. Streamlit uses nested Material icon spans whose text is a glyph name such as `expand_more`, and broad font rules turn those names into visible, overlapping text.

## Shadow and elevation

| Token | Value | Use |
|---|---|---|
| `--shadow-card` | `0 1px 0 rgba(33, 26, 22, 0.04), 0 18px 50px rgba(69, 42, 30, 0.07)` | Resting shadow under wine cards and chart panels. Restrained, with some print-editorial depth. |
| `--shadow-card-hover` | `0 1px 0 rgba(33, 26, 22, 0.05), 0 24px 60px rgba(69, 42, 30, 0.10)` | Same direction, more spread. Hover state on repeated cards. |

There are deliberately no other elevation levels. Two are enough for a single-screen app; more would create a hierarchy users try to read meaning into.

## Editorial components

A few custom HTML components in `src/decant/ui/editorial.py` cover read-only surfaces where native Streamlit widgets look too plain:

| Class | Renders |
|---|---|
| `.cellar-snapshot`, `.editorial-stat-grid` | High-level stat tiles with a printed top rule |
| `.feature-profile`, `.feature-profile-grid` | Palate values as horizontal tasting bars, instead of five separate `st.metric` blocks |
| `.ranked-list` | Top Regions and Top Wines as numbered editorial rows |
| `.gallery-result-line`, `.wine-card-title`, `.wine-card-facts`, `.wine-card-img-placeholder` | A bottle-note feel in the gallery, even without an uploaded photo |

Use native Streamlit inputs for interaction and these components for read-only summaries, rankings and feature profiles.

## Radii

| Token | Value | Use |
|---|---|---|
| `--radius-card` | `8px` | Wine cards, hero card, info panels, gallery image placeholders |
| `--radius-button` | `8px` | Buttons, inputs, selectboxes, the auth popover |

## The Plotly mirror

The `_THEME` dict in `src/decant/ui/components.py` mirrors the CSS palette for charts. The keys are simpler (no `--` prefix, snake_case), but the values match exactly:

| `_THEME` key | CSS variable |
|---|---|
| `bg` | `--bg-primary` |
| `bg_card` | `--card-bg` |
| `text` | `--text-primary` |
| `text_muted` | `--text-muted` |
| `accent` | `--terracotta` |
| `olive` | `--olive` |
| `wine` | `--wine` |
| `wine_fill` | `--wine-fill` |
| `font_family` | `--font-body` |

Plotly can't read CSS variables, so the values are duplicated. Change one side, change the other. A test in `tests/test_styles.py` pins the most important values; extend it when you add tokens that need cross-checking.

### Wine-category chart colours

These live in `UIConstants.WINE_COLORS_CHART`, are imported by `components.py`, and aren't general UI accents.

They differ from the muted CSS feature-bar tokens (`--gold`, `--wine`, `--rose`, `--orange`) on purpose. On the combined palate radar every wine colour overlaps in one plot, and the brand tokens are all warm and close in value, so their translucent fills blended into one mass. The chart palette pulls the hues apart and gives each colour its own marker `symbol` (used by `create_consolidated_palate_radar`), so overlapping traces stay distinguishable, including for colour-blind readers. Fills stay light so stacked overlaps don't muddy. The feature-bar tokens on the cards are unchanged, because distinctness only matters where colours overlap.

| Wine colour | Primary | Fill | Marker |
|---|---|---|---|
| White | `#C9A227` | `rgba(201, 162, 39, 0.12)` | circle |
| Red | `#B0142F` | `rgba(176, 20, 47, 0.12)` | diamond |
| Rosé | `#E879A6` | `rgba(232, 121, 166, 0.12)` | square |
| Orange | `#D2691E` | `rgba(210, 105, 30, 0.12)` | triangle-up |

## What the system deliberately doesn't have

- No dark mode. Phase 4 dropped it. Bringing it back means a full theme switcher, not a few overrides.
- No success, warning or error colour set. `st.success`, `st.error` and `st.warning` are used as they are. Custom theming is a to-do if they ever feel jarring.
- No scale of muted colours (`--muted-100`, `--muted-200` and so on). The three text colours plus `card-border` are the only neutrals. More would mean choosing between "-300 or -400" when the answer doesn't matter.
- No spacing-scale tokens (`--space-1`, `--space-2` and so on). Streamlit's own spacing (`st.columns`, `st.divider`, the gap between widgets) is the only source; a spacing scale on top fights the framework. If one spot needs a specific pixel value, use the number inline with a comment saying why.

## Watching for drift

The likeliest way this breaks is values drifting between the CSS variables and `_THEME`. Two things help:

1. The four `test_styles.py` assertions on the config palette (`TestConfigThemeConsistency`) catch drift between `.streamlit/config.toml` and the CSS.
2. A literal hex code (for example `#7A1730`) found outside the source-of-truth definitions is a leak. Replace it with a token or with `UIConstants.WINE_COLORS_CHART`.

The audit that produced this doc found six leaks, and all now use tokens. If a later audit finds more, apply the same fix: replace the literal with a token, or add a token first if none fits.

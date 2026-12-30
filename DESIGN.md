# Design

Decant looks like bottles on a shelf. Every bottle has a mosaic on its label, and one wine fills the screen with its colour. The styles are in `web/app/globals.css` and the bottles in `web/app/Drawing.tsx`.

## Colour

Mint `#dcefe6` is the page without a wine. Dark green `#14302a` is for text, the menu and the main button. Other buttons are white. Don't use blue.

| Wine | Page and label | Shapes on the label | Glass |
|---|---|---|---|
| White | `#ffd84a` | Green, pale yellow | Olive |
| Red | `#b3163f` | Pink, pale pink | Dark green |
| Rosé | `#ffa9b8` | Dark pink, pale pink | Pink |
| Orange | `#ff9a3d` | Rust, pale orange | Dark orange |
| Unknown | Mint | Grey green | Grey green |

On a red page the text and the main button are white.

Set `data-wine` on an element to give it and everything inside it a wine's colours. Add the class `scene` to a child of `main` and the whole page takes them too.

The app is light only, because it is used in bright shops.

## Bottles and mosaics

A wine's name, producer and colour choose its bottle shape and mosaic, so a wine keeps its look. They are drawings and say nothing about the real bottle. The mosaic belongs on labels and along the shelf edge. Don't use it as a grid of squares: with a button below, that looks like a robot check.

A score is printed on the label under the mosaic. A label photo takes the mosaic's place. Drawings are hidden from screen readers, so always write the wine's details and scores out too.

## Type and shape

The font is Bricolage Grotesque, from 500 for text to 800 for headings and scores. Buttons, fields and choices are fully round. There are no shadows or gradients.

## Layout

On a phone the menu floats at the bottom, under the thumb. When a screen has its own buttons there, the menu moves to the top. On a wider screen it is always at the top.

One wine stands at the right with the text beside it. On a found wine the score comes right under the name, before any other detail, so it is on screen without scrolling. The cellar is shelves of three bottles on most phones. A wine you open takes a whole row in its own colour.

From 64rem wide the app uses the whole window. The phone rules stay untouched: everything for a computer is in one block at the end of `globals.css`.

- In the cellar the shelves run the full width. The bottle you click is lifted off its shelf, and a panel in its colour describes it at the right.
- On a found wine the bottle stands in the middle, with its details and buttons at the left, and the score and your own history at the right.
- On a form the bottle stays in sight at the left while the questions run at the right.

## Icon

`web/app/icon.svg` is a bottle with a mosaic label on yellow. After changing it, run `node scripts/icons.mjs` in `web/` to redraw the sizes for phones.

## Motion

When a wine is found, its bottle is put down on the page. While you wait, a blank bottle pulses. Both stop when the phone asks for less motion.

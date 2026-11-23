# Layouts

Each folder here is one complete page layout for the viewer. They all run the same engine
(`../src/`: 3D viewer, search, routing, guidance), so they behave the same and differ only in
how the screen is arranged.

| Folder | What it looks like |
|---|---|
| `studio/` | Map-app style: a sidebar on the left with the house, view switch, search bar, quick filters and results; directions as a card over the view; a tool bar at the bottom with icons; floor plan and captured frame as corner cards; loading screen, first-visit tips, a help window (`?`), `/` to search, collapsible sidebar, layout switcher. |
| `classic/` | The original layout: stacked panels on the left (house, search, tools), captured frame and floor plan on the right, status bar at the bottom. |

## Choose which one the site opens with

Open `../index.html` and change one line:

```js
const DEFAULT_UI = 'studio';   // or 'classic'
```

Then rebuild (`npm run build` in `frontend/`). The site's main link opens that layout.

Without changing anything you can try another one by adding `?ui=<folder>` to a link, for
example `/?ui=classic&scene=house`, or with the *Layout* menu at the bottom of Studio's sidebar.

## Delete one you don't want

Delete its folder (for example `ui/classic/`) and rebuild. Nothing else needs editing: the build
finds the layouts that exist, the main link falls back to one that is still there, and Studio's
*Layout* menu lists only the remaining ones.

## Add your own

Copy a folder (say `studio/` to `mine/`), change its HTML and CSS, and rebuild. Keep the element
ids the engine looks for (the ones in `studio/index.html`: `search-input`, `obj-list-items`,
`nav-panel`, `minimap`, `toolbar` buttons and so on); anything else is free to change. A layout
can react to two events from the engine: `load-progress` (download percentage) and
`scene-ready` (the house is loaded).

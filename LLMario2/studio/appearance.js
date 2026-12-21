"use strict";
function setupAppearance(saved) {
  const root = document.documentElement;
  const dialog = document.querySelector("#appearance");
  const form = dialog.querySelector("form");
  const { theme, font } = form.elements;
  const dark = matchMedia("(prefers-color-scheme: dark)");

  function apply() {
    root.dataset.theme = theme.value === "system"
      ? (dark.matches ? "midnight" : "alpine")
      : theme.value;
    root.dataset.font = font.value;
  }

  function save() {
    apply();
    native("appearance", { theme: theme.value, font: font.value }).catch(error => notice(error.message));
  }

  theme.value = saved?.theme;
  font.value = saved?.font;
  if (!theme.value) theme.value = "system";
  if (!font.value) font.value = "classic";
  apply();
  dark.addEventListener("change", apply);
  form.addEventListener("change", save);
  document.querySelector("#reset-look").onclick = () => {
    theme.value = "system";
    font.value = "classic";
    save();
  };
  document.querySelector("#open-appearance").onclick = () => dialog.showModal();
}

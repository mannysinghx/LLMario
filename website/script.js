const themes = document.querySelector(".themes");
const choices = themes.querySelectorAll("button");
function previewTheme(choice) {
  document.documentElement.dataset.theme = choice.dataset.choice;
  choices.forEach(button => button.setAttribute("aria-pressed", button === choice));
}
choices.forEach(button => button.addEventListener("click", () => previewTheme(button)));
if (window.matchMedia("(prefers-color-scheme: dark)").matches) {
  previewTheme(themes.querySelector('[data-choice="midnight"]'));
}
themes.hidden = false;

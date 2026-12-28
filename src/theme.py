import gradio as gr
import plotly.io as pio

from src.data import ROOT

ASSETS = ROOT / "assets"
TRACK = "#4F3F94"
TRACK_MID = "#7565C9"
TEAL = "#138A85"
CLAY = "#C9603A"
STONE = "#8A879C"
SERIES = [TRACK_MID, TEAL, CLAY, STONE]
SCALE = [[0, "#D9D3F5"], [0.5, "#7565C9"], [1, "#2D2163"]]
FONT = "Archivo, system-ui, sans-serif"
HEAD = """
<meta name="theme-color" content="#4F3F94">
<script>
const tabIcons = {
  "Overview": "overview", "Forecast": "forecast", "Global & Continental": "world", "Athletes": "athletes",
  "Schedule & Venues": "schedule", "Results": "results", "Spotlight & Duel": "duel", "Time Machine": "time",
  "About the model": "about",
};
new MutationObserver(() => {
  document.querySelectorAll('[role="tablist"] button, .overflow-dropdown button').forEach((button) => {
    const icon = tabIcons[button.textContent.trim()];
    if (icon && button.dataset.icon !== icon) button.dataset.icon = icon;
  });
}).observe(document.documentElement, {subtree: true, childList: true, characterData: true});
window.addEventListener("load", () => {
  [1000, 3000].forEach((delay) => setTimeout(() => window.dispatchEvent(new Event("resize")), delay));
});
document.addEventListener("click", (event) => {
  const wrap = event.target.closest(".secondary-wrap");
  if (wrap && event.target.tagName !== "INPUT" && !event.target.closest(".remove-all")) {
    wrap.querySelector("input")?.focus();
  }
});
if (window.matchMedia("(max-width: 768px)").matches) {
  let tries = 0;
  let closed = 0;
  const timer = setInterval(() => {
    const button = document.querySelector(".sidebar.open .toggle-button");
    if (button) {
      button.click();
      closed = 0;
    } else if (document.querySelector(".sidebar")) {
      closed += 1;
    }
    tries += 1;
    if (closed > 8 || tries > 60) clearInterval(timer);
  }, 250);
  document.addEventListener("pointerdown", (event) => {
    if (event.isTrusted) clearInterval(timer);
  }, {once: true});
}
</script>
"""

pio.templates["track"] = pio.templates["plotly"]
pio.templates["track"].layout.update(
    colorway=SERIES,
    font={"family": FONT, "size": 13},
    title={"font": {"size": 16}, "x": 0.02, "xref": "container", "xanchor": "left"},
    hoverlabel={"font": {"family": FONT}},
    colorscale={"sequential": SCALE},
    margin={"l": 8, "r": 8, "t": 56, "b": 8},
)
pio.templates.default = "track"
gr.set_static_paths([ASSETS])


class Track(gr.themes.Base):
    def __init__(self):
        violet = gr.themes.Color(
            "#F3F1FB", "#E6E2F7", "#CDC5EF", "#B1A4E4", "#9284D6", "#7565C9",
            "#5F4EB0", "#4F3F94", "#3D3172", "#2D2455", "#1C1637", name="track",
        )
        stone = gr.themes.Color(
            "#F7F6FA", "#EFEDF4", "#DEDBE8", "#C6C2D4", "#9C98AF", "#6F6B83",
            "#55516A", "#403C55", "#2A263F", "#1B182E", "#131022", name="stone",
        )
        super().__init__(
            primary_hue=violet, neutral_hue=stone, radius_size=gr.themes.sizes.radius_sm,
            spacing_size=gr.themes.sizes.spacing_md, font=["Archivo", "system-ui", "sans-serif"],
            font_mono=["ui-monospace", "monospace"],
        )
        self.set(
            body_background_fill="#FFFFFF", body_background_fill_dark="*neutral_950",
            body_text_color="*neutral_900", body_text_color_dark="#ECEAF5",
            body_text_color_subdued="*neutral_500", body_text_color_subdued_dark="#A9A5BD",
            block_background_fill="transparent", block_background_fill_dark="transparent",
            block_shadow="none", block_shadow_dark="none",
            block_border_width="0px",
            block_title_text_color="*neutral_600", block_title_text_color_dark="#CBC7DC",
            block_info_text_color="*neutral_600", block_info_text_color_dark="#CBC7DC",
            color_accent="*primary_600",
            input_border_width="1px", input_border_color="*neutral_400", input_border_color_dark="*neutral_500",
            input_background_fill="#FFFFFF", input_background_fill_dark="*neutral_900",
            block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
            button_primary_background_fill="*primary_700", button_primary_background_fill_dark="*primary_600",
            button_primary_background_fill_hover="*primary_800", button_primary_background_fill_hover_dark="*primary_700",
            button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#FFFFFF",
        )


def css():
    return (ASSETS / "style.css").read_text(encoding="utf-8")

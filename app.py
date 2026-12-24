import os

import gradio as gr

with gr.Blocks(title="Olympic Forecast Engine") as demo:
    gr.Markdown("# Olympic Forecast Engine\nWork in progress.")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))

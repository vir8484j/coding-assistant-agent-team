from typing import Dict, Any
import streamlit as st
from agno.agent import Agent
from agno.models.groq import Groq
from agno.models.google import Gemini
from e2b_code_interpreter import Sandbox
import os
from PIL import Image

# ---------------- Session Setup ---------------- #
def init_state() -> None:
    if "groq_token" not in st.session_state:
        st.session_state.groq_token = ""
    if "gemini_token" not in st.session_state:
        st.session_state.gemini_token = ""
    if "sandbox_key" not in st.session_state:
        st.session_state.sandbox_key = ""
    if "sandbox_env" not in st.session_state:
        st.session_state.sandbox_env = None

# ---------------- Sidebar ---------------- #
def config_panel() -> None:
    with st.sidebar:
        st.header("🔑 API Keys Setup")
        st.session_state.groq_token = st.text_input(
            "Groq Access Token",
            value=st.session_state.groq_token,
            type="password",
        )
        st.session_state.gemini_token = st.text_input(
            "Gemini Access Token",
            value=st.session_state.gemini_token,
            type="password",
        )
        st.session_state.sandbox_key = st.text_input(
            "Sandbox Key",
            value=st.session_state.sandbox_key,
            type="password",
        )
        st.session_state.lang_choice = st.selectbox(
            "Select Language (UI Only)",
            ["Python", "JavaScript", "C++"],
            index=0
        )

# ---------------- Agent Creation ---------------- #
def make_agents() -> tuple[Agent, Agent, Agent]:
    image_agent = Agent(
        model=Gemini(id="gemini-2.0-flash", api_key=st.session_state.gemini_token),
        markdown=True,
    )

    solver_agent = Agent(
        model=Groq(
            id="openai/gpt-oss-20b",
            api_key=st.session_state.groq_token,
            system_prompt="""You are a skilled coding problem solver. 
            Your tasks include:
            1. Analyzing coding challenges
            2. Producing optimal and clean solutions with comments
            3. Using type hints and handling edge cases
            4. Returning code that can run in a sandboxed environment"""
        ),
        markdown=True,
    )

    runner_agent = Agent(
        model=Groq(
            id="openai/gpt-oss-20b",
            api_key=st.session_state.groq_token,
            system_prompt="""You specialize in executing code.
            Steps:
            1. Run given code inside sandbox
            2. Capture and explain outputs/logs
            3. If errors occur, provide analysis and suggestions
            Always ensure clarity and safety in results."""
        ),
        markdown=True,
    )

    return image_agent, solver_agent, runner_agent

# ---------------- Sandbox ---------------- #
def reset_sandbox() -> None:
    try:
        if st.session_state.sandbox_env:
            try:
                st.session_state.sandbox_env.close()
            except:
                pass
        os.environ["E2B_API_KEY"] = st.session_state.sandbox_key
        st.session_state.sandbox_env = Sandbox(timeout=60)
    except Exception as e:
        st.error(f"Sandbox init failed: {str(e)}")
        st.session_state.sandbox_env = None

def sandbox_exec(code: str) -> Dict[str, Any]:
    if not st.session_state.sandbox_env:
        reset_sandbox()
    execution = st.session_state.sandbox_env.run_code(code)
    return {"logs": execution.logs, "files": st.session_state.sandbox_env.files.list("/")}

# ---------------- Image Handler ---------------- #
def analyze_with_gemini(image_agent: Agent, picture: Image) -> str:
    msg = """Examine this picture and extract coding problem description:
    - State the problem clearly
    - Mention sample input/output
    - Note constraints
    Return as a natural language problem statement."""
    temp_file = "tmp_img.png"
    try:
        if picture.mode != "RGB":
            picture = picture.convert("RGB")
        picture.save(temp_file, format="PNG")

        resp = image_agent.run(msg, images=[{"filepath": temp_file}])
        return resp.content
    except Exception as e:
        st.error(f"Gemini failed: {str(e)}")
        return "❌ Unable to analyze image. Try again."
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)

# ---------------- Code Runner ---------------- #
def run_with_agent(runner_agent: Agent, code: str, env: Sandbox) -> str:
    try:
        env.set_timeout(30)
        result = env.run_code(code)

        if result.error:
            if "TimeoutException" in str(result.error):
                return "⚠️ Timeout: Execution took more than 30s."
            err_prompt = f"Error occurred:\n{result.error}\nExplain the issue clearly."
            resp = runner_agent.run(err_prompt)
            return f"⚠️ Error:\n{resp.content}"

        try:
            files = env.files.list("/")
        except:
            files = []

        summary = f"Logs: {result.logs}\nFiles: {files}"
        resp = runner_agent.run(f"Execution result:\n{summary}\nExplain outputs clearly.")
        return resp.content
    except Exception as e:
        try:
            reset_sandbox()
        except:
            pass
        return f"Sandbox error: {str(e)}"

# ---------------- Main App ---------------- #
def main() -> None:
    st.title("⚡ Smart Code Assistant")

    init_state()
    config_panel()
    with st.sidebar:
        st.caption("⏱ Execution timeout limit: 30s")

    if not (st.session_state.groq_token and st.session_state.gemini_token and st.session_state.sandbox_key):
        st.warning("Enter all API keys to continue.")
        return

    img_agent, solver, runner = make_agents()

    uploaded = st.file_uploader("📤 Drop an image with code problem (optional)", type=["png", "jpg", "jpeg"])
    if uploaded:
        st.image(uploaded, caption="Your Uploaded Image", use_container_width=True)

    text_query = st.text_area(
        "📝 Or describe your problem:",
        placeholder="E.g., Create a function to reverse a string with examples.",
        height=100,
    )

    if st.button("🚀 Solve and Run"):
        if uploaded and not text_query:
            with st.spinner("Analyzing image..."):
                try:
                    img = Image.open(uploaded)
                    prob_desc = analyze_with_gemini(img_agent, img)
                    if prob_desc.startswith("❌"):
                        st.error(prob_desc)
                        return
                    st.info("Problem Extracted:")
                    st.write(prob_desc)
                    with st.spinner("Generating code..."):
                        resp = solver.run(prob_desc)
                except Exception as e:
                    st.error(f"Image handling failed: {str(e)}")
                    return

        elif text_query and not uploaded:
            with st.spinner("Generating code..."):
                resp = solver.run(text_query)

        elif uploaded and text_query:
            st.error("Choose either text or image, not both.")
            return
        else:
            st.warning("Provide either an image or a text description.")
            return

        if "resp" in locals():
            st.divider()
            st.subheader("💻 Generated Code")
            code_parts = resp.content.split("```{st.session_state.lang_choice}")
            if len(code_parts) > 1:
                code = code_parts[1].split("```")[0].strip()
                st.code(code, language=st.session_state.lang_choice)

                with st.spinner("Running code..."):
                    reset_sandbox()
                    if st.session_state.sandbox_env:
                        results = run_with_agent(runner, code, st.session_state.sandbox_env)
                        st.divider()
                        st.subheader("📊 Results")
                        st.markdown(results)
                        try:
                            files = st.session_state.sandbox_env.files.list("/")
                            if files:
                                st.markdown("📂 Output Files")
                                st.json(files)
                        except:
                            pass

if __name__ == "__main__":
    main()

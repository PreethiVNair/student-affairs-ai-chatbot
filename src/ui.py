"""Streamlit UI.  (Member 4)  Chat input, session-state history, ALWAYS-visible sidebar emergency button,
banner, source display, no persistent logging, cached model loading, safe fallback on any exception."""
import streamlit as st

from src import chatbot


@st.cache_resource(show_spinner="Loading models...")
def _warm():
    try:
        return chatbot.warmup()
    except Exception:
        return "unknown"


def _esc(text):
    return text.replace("$", r"\$")          # '$200' must not start LaTeX in Streamlit markdown


def _safe_generate(prompt):
    try:
        return chatbot.generate_response(prompt)
    except Exception:
        return {"text": chatbot.templates().get("safe_fallback", chatbot.HARDCODED_FALLBACK), "source": None,
                "escalated": True, "reason": "model_error", "mode": "unknown", "details": {}}


def _render_message(msg):
    with st.chat_message(msg["role"]):
        st.markdown(_esc(msg["content"]))
        meta = msg.get("meta")
        if meta:
            if meta["escalated"]:
                st.caption(f"Referred to a human - reason: {meta['reason']}")
            elif meta["source"]:
                st.caption(f"Source: {meta['source']}")
            with st.expander("How was this produced?"):
                st.write({"mode": meta["mode"], **{k: v for k, v in meta["details"].items() if v not in (None, [])}})


def main():
    st.set_page_config(page_title="Student Affairs Chatbot (Educational PoC)", page_icon="🎓")
    mode = _warm() and chatbot.current_mode()
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("show_emergency", False)

    # sidebar: the emergency button is always rendered, whatever the models are doing
    with st.sidebar:
        st.header("Need urgent help?")
        if st.button("🆘 Emergency resources", type="primary", use_container_width=True, key="emergency"):
            st.session_state.show_emergency = True
        if st.session_state.show_emergency:
            st.error(chatbot.emergency_text())
            st.caption(chatbot.ssa_contact())
            if st.button("Hide", key="hide_emergency"):
                st.session_state.show_emergency = False
                st.rerun()
        st.divider()
        st.caption(f"Mode: **{mode}**")
        if mode == "mock":
            st.warning("Mock components are in use. Answers are not machine-learning results.")
        st.caption("Messages stay in this browser session only; nothing is logged or saved.")
        if st.button("Clear conversation", key="clear"):
            st.session_state.messages = []
            st.rerun()

    st.title("🎓 Student Affairs Chatbot")
    st.warning(chatbot.banner())
    if not st.session_state.messages:
        st.caption("Ask about OSAP and awards, your timetable and courses, fees and payments, withdrawal and refunds, "
                   "or Student Portal access. For anything else I will point you to a person.")
    for msg in st.session_state.messages:
        _render_message(msg)

    prompt = st.chat_input("Type your question here")
    if prompt is not None:
        st.session_state.messages.append({"role": "user", "content": prompt if prompt.strip() else "(empty message)"})
        _render_message(st.session_state.messages[-1])
        resp = _safe_generate(prompt)
        st.session_state.messages.append({"role": "assistant", "content": resp["text"], "meta": resp})
        _render_message(st.session_state.messages[-1])

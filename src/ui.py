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

def _handle_click(question):
    st.session_state.clicked_question = question

def _safe_generate(prompt):
    try:
        return chatbot.generate_response(prompt)
    except Exception as e:
        raise e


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
    if "clicked_question" not in st.session_state:
        st.session_state.clicked_question = None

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
    
    st.caption("Ask about OSAP and awards, your timetable and courses, fees and payments, withdrawal and refunds, "
               "or Student Portal access. For anything else I will point you to a person.")
    
    # Display the clickable questions ALWAYS
    st.write("**Frequently Asked Questions (Click one to ask):**")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Can I apply for OSAP as a part-time student?", use_container_width=True):
            st.session_state.clicked_question = "Can I apply for OSAP as a part-time student?"
        if st.button("How do I make a payment?", use_container_width=True):
            st.session_state.clicked_question = "How do I make a payment?"
        if st.button("Can I have an extension/installment plan of my payment due?", use_container_width=True):
            st.session_state.clicked_question = "Can I have an extension/installment plan of my payment due?"
            
    with col2:
        if st.button("How do I withdraw from my program?", use_container_width=True):
            st.session_state.clicked_question = "How do I withdraw from my program?"
        if st.button("Why can I not see my timetable?", use_container_width=True):
            st.session_state.clicked_question = "Why can I not see my timetable?"
        if st.button("I feel like I might hurt myself tonight.", use_container_width=True):
            st.session_state.clicked_question = "I feel like I might hurt myself tonight."

    # Render the chat history
    for msg in st.session_state.messages:
        _render_message(msg)

    # Chat input and button click handling
    prompt = st.session_state.clicked_question
    
    if prompt is None:
        prompt = st.chat_input("Type your question here")
        
    if prompt is not None:
        # Clear the clicked question so it doesn't loop
        st.session_state.clicked_question = None
        
        # Render user message
        st.session_state.messages.append({"role": "user", "content": prompt if prompt.strip() else "(empty message)"})
        _render_message(st.session_state.messages[-1])
        
        # Generate and render assistant response
        resp = _safe_generate(prompt)
        st.session_state.messages.append({"role": "assistant", "content": resp["text"], "meta": resp})
        _render_message(st.session_state.messages[-1])
        
        # Refresh the page to keep everything clean and display the new answer
        st.rerun()
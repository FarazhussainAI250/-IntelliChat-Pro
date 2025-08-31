import time
import streamlit as st
from dotenv import load_dotenv

from langchain.memory import (
    ConversationBufferMemory,
    ConversationSummaryMemory,
    ConversationBufferWindowMemory,
)
from langchain.chains import ConversationChain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
# ---------------- Setup ----------------
st.set_page_config(page_title="IntelliChat 🤖 Pro", page_icon="🤖")

# Custom CSS with Google Fonts
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

        .title-container {
            text-align: center;
            padding: 10px;
            background: linear-gradient(90deg, #6a11cb, #2575fc);
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.3);
            color: white;
            font-family: 'Poppins', sans-serif;
        }
        .title-container h1 {
            font-size: 3em;
            font-weight: 700;
            margin: 0;
            letter-spacing: 2px;
        }
        .subtitle {
            font-size: 1.2em;
            font-style: italic;
            color: #f0f0f0;
            font-weight: 400;
        }
    </style>
    <div class="title-container">
        <h1>🤖 IntelliChat Pro</h1>
        <p class="subtitle">Your Smart AI Assistant</p>
    </div>
""", unsafe_allow_html=True)




# ---------------- Session Init ----------------
if "chats" not in st.session_state:
    st.session_state.chats = {"Chat 1": {"memory": None, "mode": "🧠 General Assistant"}}
    st.session_state.active_chat = "Chat 1"
    st.session_state.chat_count = 1

# ---------------- Sidebar ----------------
with st.sidebar:
    # -------- Provider & API Key --------
    st.subheader("⚙️ Provider")
    provider = st.selectbox("Choose Provider", ["Groq", "OpenAI"], index=0)

    st.subheader("🔑 API Key")
    api_key = st.text_input(f"Enter your {provider} API Key", type="password")
    if not api_key:
        st.warning("⚠️ Please enter your API key to start chatting.")

    st.markdown("---")

    # -------- Chats Section --------
    st.subheader("💬 Chats")

    for chat_name in list(st.session_state.chats.keys()):
        col1, col2 = st.columns([4, 1])

        # Chat button
        with col1:
            if st.button(chat_name, key=f"open_{chat_name}"):
                st.session_state.active_chat = chat_name

        # Popover menu
        with col2:
            with st.popover("⋮"):
                # Rename option
                new_title = st.text_input(
                    "Rename chat",
                    value=chat_name,
                    key=f"rename_{chat_name}"
                )
                if new_title and new_title != chat_name:
                    st.session_state.chats[new_title] = st.session_state.chats.pop(chat_name)
                    if st.session_state.active_chat == chat_name:
                        st.session_state.active_chat = new_title
                    st.rerun()

                # Clear chat
                if st.button("🧹 Clear", key=f"clear_{chat_name}"):
                    st.session_state.chats[chat_name]["memory"] = None
                    st.rerun()

                # Delete chat
                if st.button("🗑️ Delete", key=f"delete_{chat_name}"):
                    if len(st.session_state.chats) > 1:
                        del st.session_state.chats[chat_name]
                        if st.session_state.active_chat == chat_name:
                            st.session_state.active_chat = list(st.session_state.chats.keys())[0]
                        st.rerun()
                    else:
                        st.warning("At least one chat must remain.")

    # New chat button
    if st.button("➕ New Chat"):
        st.session_state.chat_count += 1
        new_chat = f"Chat {st.session_state.chat_count}"
        st.session_state.chats[new_chat] = {"memory": None, "mode": "🧠 General Assistant"}
        st.session_state.active_chat = new_chat
        st.rerun()

    st.markdown("---")

    # -------- Controls Section --------
    st.subheader("⚙️ Controls")

    if provider == "Groq":
        model_name = st.selectbox(
            "Groq Model", ["gemma2-9b-it", "llama-3.3-70b-versatile"], index=0
        )
    else:  # OpenAI
        model_name = st.selectbox(
            "OpenAI Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], index=0
        )

    temperature = st.slider("Temperature", 0.0, 1.0, 0.7)
    max_tokens = st.slider("Max Tokens", 50, 3000, 512)

    mode = st.selectbox(
        "Assistant Mode",
        ["🎓 Teaching Assistant", "👨‍💻 Coding Helper", "🌍 Translator", "🧠 General Assistant"],
        index=0,
    )
    st.session_state.chats[st.session_state.active_chat]["mode"] = mode

    preset_prompts = {
        "🎓 Teaching Assistant": "You are a helpful, concise teaching assistant.",
        "👨‍💻 Coding Helper": "You are a precise coding assistant. Respond with minimal prose and correct code.",
        "🌍 Translator": "You are a professional translator. Translate to Roman Urdu + English side-by-side.",
        "🧠 General Assistant": "You are a friendly, efficient assistant.",
    }
    system_prompt = preset_prompts[mode]

    memory_type = st.selectbox("Memory Type", ["Buffer", "Summary", "Window"], index=0)
    window_k = st.slider("Window size", 2, 20, 6) if memory_type == "Window" else None


# ✅ Stop execution if API key is missing
if not api_key:
    st.stop()

# ---------------- LLM Import ----------------
if provider == "Groq":
    from langchain_groq import ChatGroq
    def get_llm():
        return ChatGroq(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            groq_api_key=api_key
        )
else:
    from langchain_openai import ChatOpenAI
    def get_llm():
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key
        )

# ---------------- Memory per Chat ----------------
active_chat = st.session_state.active_chat
if st.session_state.chats[active_chat]["memory"] is None:
    if memory_type == "Buffer":
        memory = ConversationBufferMemory(return_messages=True)
    elif memory_type == "Summary":
        memory = ConversationSummaryMemory(llm=get_llm(), return_messages=True)
    elif memory_type == "Window":
        memory = ConversationBufferWindowMemory(k=window_k, return_messages=True)
    else:
        memory = ConversationBufferMemory(return_messages=True)
    st.session_state.chats[active_chat]["memory"] = memory
else:
    memory = st.session_state.chats[active_chat]["memory"]

# ---------------- LLM + Chain ----------------
llm = get_llm()
prompt = ChatPromptTemplate.from_messages(
    [("system", system_prompt), MessagesPlaceholder("history"), ("human", "{input}")]
)
conversation = ConversationChain(llm=llm, memory=memory, prompt=prompt, verbose=False)

# ---------------- Render Chat History ----------------
for msg in memory.chat_memory.messages:
    role = getattr(msg, "type", "ai")
    if role == "human":
        st.chat_message("user").markdown(msg.content)
    else:
        st.chat_message("assistant").markdown(msg.content)

# ---------------- Chat Input ----------------
user_input = st.chat_input("Type your message…", key=f"input_{active_chat}")
if user_input:
    st.chat_message("user").markdown(user_input)

    if active_chat.startswith("Chat ") and len(memory.chat_memory.messages) == 0:
        auto_title = user_input[:30]
        st.session_state.chats[auto_title] = st.session_state.chats.pop(active_chat)
        st.session_state.active_chat = auto_title
        active_chat = auto_title

    full_response = conversation.predict(input=user_input)
    placeholder = st.chat_message("assistant").empty()
    accum = ""
    for ch in full_response:
        accum += ch
        placeholder.markdown(accum)
        time.sleep(0.012)

# ---------------- Download PDF ----------------
if memory.chat_memory.messages:
    pdf_buffer = BytesIO()
    c = canvas.Canvas(pdf_buffer, pagesize=letter)
    width, height = letter
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 40, f"Chat History - {active_chat}")
    c.setFont("Helvetica", 11)
    y = height - 70
    for m in memory.chat_memory.messages:
        role = getattr(m, "type", "ai").upper()
        text = f"{role}: {m.content}"
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 15
            if y < 40:
                c.showPage()
                c.setFont("Helvetica", 11)
                y = height - 50
    c.save()
    pdf_buffer.seek(0)
    st.download_button(
        "📥 Download Chat (.pdf)",
        data=pdf_buffer,
        file_name=f"{active_chat}.pdf",
        mime="application/pdf",
    )

st.caption("Made with LangChain + OpenAI/Groq — Developed by Faraz Hussain.")



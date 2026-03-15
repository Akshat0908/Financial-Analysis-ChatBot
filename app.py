import streamlit as st
import os
import sys
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

# Ensure utils and models can be imported
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from models.llm import get_chatgroq_model
from utils.rag_utils import process_document, get_rag_context, clear_vector_store
from utils.search_utils import perform_web_search

@tool
def web_search_tool(query: str) -> str:
    """Use this tool to perform a real-time web search when you lack knowledge about a topic, current events, or need up-to-date data (e.g., stock market news)."""
    return perform_web_search(query)

def get_chat_response(chat_model, messages, system_prompt, use_rag=False):
    """Get response from the chat model, utilizing tools and RAG if needed"""
    try:
        # Bind the web search tool
        model_with_tools = chat_model.bind_tools([web_search_tool])
        
        # Prepare messages for the model
        formatted_messages = [SystemMessage(content=system_prompt)]
        
        # Add conversation history
        for idx, msg in enumerate(messages):
            if msg["role"] == "user":
                # If this is the latest user message and RAG is active, append context
                if use_rag and idx == len(messages) - 1:
                    context = get_rag_context(msg["content"])
                    if context:
                        content = f"Context from uploaded document:\n{context}\n\nQuestion: {msg['content']}"
                        formatted_messages.append(HumanMessage(content=content))
                    else:
                        formatted_messages.append(HumanMessage(content=msg["content"]))
                else:
                    formatted_messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                formatted_messages.append(AIMessage(content=msg["content"]))
            elif msg["role"] == "tool":
                formatted_messages.append(msg["content"]) # It's already a ToolMessage
        
        # Get initial response from model (it might decide to use a tool)
        response = model_with_tools.invoke(formatted_messages)
        
        # Handle Tool Calls
        if hasattr(response, 'tool_calls') and response.tool_calls:
            formatted_messages.append(response) # Append AIMessage with tool_calls
            for tool_call in response.tool_calls:
                if tool_call["name"] == "web_search_tool":
                    st.toast(f"Searching web for: {tool_call['args'].get('query', '')}")
                    search_result = web_search_tool.invoke(tool_call["args"])
                    tool_msg = ToolMessage(tool_call_id=tool_call["id"], content=str(search_result))
                    formatted_messages.append(tool_msg)
            
            # Get final response after tools are invoked
            response = model_with_tools.invoke(formatted_messages)
            
        return response.content
    
    except Exception as e:
        return f"Error getting response: {str(e)}"

def instructions_page():
    """Instructions and setup page"""
    st.title("The Chatbot Blueprint")
    st.markdown("Welcome! Follow these instructions to set up and use the chatbot.")
    
    st.markdown("""
    ## 🔧 Installation
                
    
    First, install the required dependencies:
    
    ```bash
    pip install -r requirements.txt
    ```
    
    ## Configurations
    
    Create a `.env` file in the root directory and add your API keys:
    ```
    GROQ_API_KEY=your_key_here
    OPENAI_API_KEY=your_key_here
    ```
    
    ## Features
    - **RAG Integration**: Upload a PDF or TXT file on the Chat page to chat with your documents.
    - **Web Search**: The chatbot will autonomously search the web if it lacks information.
    - **Response Modes**: Toggle between Concise and Detailed answers.
    
    Ready to start chatting? Navigate to the **Chat** page using the sidebar! 
    """)

def chat_page():
    """Main chat interface page"""
    st.title("🤖 Financial Analysis ChatBot")
    
    # Init settings
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "use_rag" not in st.session_state:
        st.session_state.use_rag = False
        
    chat_model = get_chatgroq_model()
    
    # Sidebar features
    with st.sidebar:
        st.subheader("⚙️ Settings")
        
        response_mode = st.radio(
            "Response Mode", 
            ["Concise", "Detailed"], 
            help="Choose how detailed the bot's responses should be."
        )
        
        st.divider()
        st.subheader("📄 Document RAG")
        st.info("Upload a financial report or document to query against it.")
        uploaded_file = st.file_uploader("Upload a PDF or TXT", type=["pdf", "txt"])
        
        if uploaded_file:
            if st.button("Process Document", use_container_width=True):
                with st.spinner("Processing Document..."):
                    # Save temporarily
                    os.makedirs("temp", exist_ok=True)
                    temp_path = os.path.join("temp", uploaded_file.name)
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    try:
                        process_document(temp_path)
                        st.session_state.use_rag = True
                        st.success("Document processed and indexed!")
                    except Exception as e:
                        st.error(f"Error processing: {e}")
                    finally:
                        if os.path.exists(temp_path):
                            os.remove(temp_path)
                            
        if st.session_state.use_rag:
            st.success("✅ RAG is Active")
            
        st.divider()
        if st.button("🗑️ Clear Chat & RAG", use_container_width=True):
            st.session_state.messages = []
            st.session_state.use_rag = False
            clear_vector_store()
            st.rerun()

    # System Prompt based on mode
    mode_instructions = {
        "Concise": "You are a concise financial analysis AI assistant. Provide short, direct, and highly focused answers. Do not elaborate unnecessarily.",
        "Detailed": "You are a detailed financial analysis AI assistant. Provide comprehensive, in-depth answers, breaking down complex topics with examples and thorough explanations."
    }
    system_prompt = mode_instructions[response_mode]
    system_prompt += "\n\nUse the `web_search_tool` if you are asked about real-time market data, recent news, or current events. If context from an uploaded document is provided, heavily factor it into your reasoning."
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a financial question or query the uploaded document..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display bot response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = get_chat_response(chat_model, st.session_state.messages, system_prompt, use_rag=st.session_state.use_rag)
                st.markdown(response)
        
        # Add bot response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

def main():
    st.set_page_config(
        page_title="Financial Analysis ChatBot",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Navigation
    with st.sidebar:
        st.title("Navigation")
        page = st.radio(
            "Go to:",
            ["Chat", "Instructions"],
            index=0
        )
        st.divider()
    
    # Route to appropriate page
    if page == "Instructions":
        instructions_page()
    if page == "Chat":
        chat_page()

if __name__ == "__main__":
    main()
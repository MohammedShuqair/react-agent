"""
Simple ReAct Agent
"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
import requests
import time
from typing import Dict, Optional, List, Tuple

from tools import calculator_tool, random_int_tool, geocode_tool, weather_tool, ls_tool, read_tool, write_tool, wikipedia_tool

# PROJECT: Create your own agent by adding tools and modifying the prompt
tools = [
    calculator_tool,
    # random_int_tool,
    # geocode_tool,
    # weather_tool,
    # read_tool,
    # write_tool,
    wikipedia_tool
]


# Consider adding a line at the beginning of the prompt to give the agent instructions for your specific use case
# This might help the agent perform better
PROMPT_TEMPLATE = """
You are a helpful AI assistant. Answer questions step by step using the available tools.

AVAILABLE TOOLS:
{tools}

INSTRUCTIONS:
- Always follow this exact format for each response
- Think through the problem step by step
- Use tools when needed for calculations or information lookup
- Provide clear final answers

FORMAT TO FOLLOW:
Question: the input question you must answer
Thought: I need to think about what to do to answer this question
Action: [choose one from: {tool_names}]
Action Input: [the input for the action]
Observation: [the result will appear here]
Thought: I now know the final answer
Final Answer: [your final answer to the question]

Current Question: {input}
Thought: {agent_scratchpad}"""

PROMPT = PromptTemplate.from_template(PROMPT_TEMPLATE)


def check_ollama_connection() -> bool:
    """Check if Ollama is running and accessible."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.RequestException:
        return False


def get_available_models() -> list:
    """Get list of available models from Ollama."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return [model['name'] for model in data.get('models', [])]
        return []
    except requests.RequestException:
        return []


def validate_model(model_name: str) -> bool:
    """Validate if a model is available in Ollama."""
    available_models = get_available_models()
    return model_name in available_models


def display_model_selection_menu() -> str:
    """Display model selection menu and return user choice."""
    print("\n" + "=" * 50)
    print("🔧 MODEL SELECTION")
    print("=" * 50)
    print(f"Current model: {CURRENT_MODEL}")
    print("\nAvailable models:")
    
    for i, model in enumerate(AVAILABLE_MODELS, 1):
        status = "✓" if validate_model(model) else "✗"
        current = " (current)" if model == CURRENT_MODEL else ""
        print(f"{i}. {model} {status}{current}")
    
    print("\nOptions:")
    print("1-3: Select model")
    print("c: Continue with current model")
    print("r: Refresh model availability")
    print("q: Quit")
    
    return input("\nChoose an option: ").strip().lower()


# Available models
AVAILABLE_MODELS = ["smollm2:360m", "smollm:360m", "qwen2.5:7b"]
DEFAULT_MODEL = "smollm2:360m"
CURRENT_MODEL = DEFAULT_MODEL

# Agent cache for performance optimization
agent_cache: Dict[str, AgentExecutor] = {}

# Simple conversation history storage (replaces deprecated ConversationBufferMemory)
conversation_history = []

# Ollama API configuration
OLLAMA_BASE_URL = "http://localhost:11434"


def create_agent(model_name: str) -> AgentExecutor:
    """Create agent with specified model, with caching for performance."""
    global agent_cache
    
    # Return cached agent if available
    if model_name in agent_cache:
        print(f"📦 Using cached agent for {model_name}")
        return agent_cache[model_name]
    
    print(f"🔨 Creating new agent for {model_name}...")
    
    try:
        agent = create_react_agent(
            llm=ChatOllama(
                model=model_name,
                temperature=0,
            ),
            tools=tools,
            prompt=PROMPT,
        )

        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors=True,
        )
        
        # Cache the agent
        agent_cache[model_name] = agent_executor
        print(f"✅ Agent created and cached for {model_name}")
        
        return agent_executor
        
    except Exception as e:
        print(f"❌ Failed to create agent for {model_name}: {str(e)}")
        raise


def switch_model(new_model: str) -> bool:
    """Switch to a new model with validation and fallback."""
    global CURRENT_MODEL
    
    # Validate model availability
    if not validate_model(new_model):
        print(f"❌ Model {new_model} is not available in Ollama")
        
        # Offer to continue with current model
        choice = input(f"Continue with current model ({CURRENT_MODEL})? [y/N]: ").strip().lower()
        if choice not in ['y', 'yes']:
            # Try fallback to default model
            if new_model != DEFAULT_MODEL and validate_model(DEFAULT_MODEL):
                print(f"🔄 Falling back to default model: {DEFAULT_MODEL}")
                CURRENT_MODEL = DEFAULT_MODEL
                return True
            return False
        return False
    
    # Switch model
    old_model = CURRENT_MODEL
    CURRENT_MODEL = new_model
    print(f"🔄 Switched from {old_model} to {new_model}")
    return True


def main():
    global CURRENT_MODEL, conversation_history
    
    print("🤖 ReAct Agent with Dynamic Model Selection")
    print("=" * 60)
    print("This agent supports multiple LLM models with conversation persistence.")
    print("Available models: smollm2:360m, smollm:360m, qwen2.5:7b")
    print("Commands: 'model' to change model, 'history' to view conversation, 'exit' to quit\n")
    
    # Check Ollama connection
    if not check_ollama_connection():
        print("❌ Cannot connect to Ollama. Please ensure Ollama is running on localhost:11434")
        return
    
    # Initialize with default model
    try:
        agent_executor = create_agent(CURRENT_MODEL)
    except Exception as e:
        print(f"❌ Failed to initialize agent: {str(e)}")
        return
    
    print(f"✅ Agent initialized with model: {CURRENT_MODEL}")
    message_count = 0

    while True:
        try:
            # Display current model in prompt
            query = input(f"📝 [{CURRENT_MODEL}] Enter your query: ").strip()
            
            if not query:
                continue
            
            # Handle special commands
            if query.lower() in ['exit', 'quit']:
                print("\n👋 Goodbye!")
                break
            elif query.lower() == 'model':
                choice = display_model_selection_menu()
                
                if choice == 'q':
                    print("\n👋 Goodbye!")
                    break
                elif choice == 'c':
                    continue
                elif choice == 'r':
                    print("🔄 Refreshing model availability...")
                    time.sleep(1)
                    continue
                elif choice.isdigit() and 1 <= int(choice) <= len(AVAILABLE_MODELS):
                    selected_model = AVAILABLE_MODELS[int(choice) - 1]
                    if switch_model(selected_model):
                        try:
                            agent_executor = create_agent(CURRENT_MODEL)
                        except Exception as e:
                            print(f"❌ Failed to create agent for {CURRENT_MODEL}: {str(e)}")
                            print(f"🔄 Falling back to previous agent")
                else:
                    print("❌ Invalid selection")
                continue
            elif query.lower() == 'history':
                print("\n📜 CONVERSATION HISTORY")
                print("=" * 40)
                if not conversation_history:
                    print("No conversation history yet.")
                else:
                    for i, (human_msg, ai_msg) in enumerate(conversation_history[-5:], 1):  # Show last 5 exchanges
                        print(f"{i}. Human: {human_msg[:80]}{'...' if len(human_msg) > 80 else ''}")
                        print(f"   AI: {ai_msg[:80]}{'...' if len(ai_msg) > 80 else ''}")
                        print()
                continue
            
            print("\n" + "-" * 60)
            print(f"🧠 Processing with {CURRENT_MODEL}...")
            
            # For smaller models, keep context minimal to avoid confusion
            context_query = query
            if conversation_history and len(conversation_history) > 0:
                # Only add minimal context for larger models
                if "qwen" in CURRENT_MODEL.lower():
                    last_human, last_ai = conversation_history[-1]
                    context_query = f"Context: Previous Q: {last_human[:30]}... A: {last_ai[:30]}...\n\nNew question: {query}"
            
            # Run the agent
            result = agent_executor.invoke({"input": context_query})
            
            # Store conversation in simple history
            conversation_history.append((query, result['output']))
            
            # Keep only last 5 exchanges to manage memory
            if len(conversation_history) > 5:
                conversation_history = conversation_history[-5:]
            
            message_count += 1
            print("-" * 60)
            print(f"✅ Final Answer: {result['output']}")
            print(f"📊 Messages in this session: {message_count}")
            
            # Prompt for model switch after each response
            if message_count % 1 == 0:  # After every message
                switch_prompt = input("\n🔧 Switch model? [y/N]: ").strip().lower()
                if switch_prompt in ['y', 'yes']:
                    choice = display_model_selection_menu()
                    if choice.isdigit() and 1 <= int(choice) <= len(AVAILABLE_MODELS):
                        selected_model = AVAILABLE_MODELS[int(choice) - 1]
                        if switch_model(selected_model):
                            try:
                                agent_executor = create_agent(CURRENT_MODEL)
                            except Exception as e:
                                print(f"❌ Failed to create agent for {CURRENT_MODEL}: {str(e)}")
            print()
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            print("🔄 Continuing with current session...\n")
            
            # Try to recover with default model if current model fails
            if CURRENT_MODEL != DEFAULT_MODEL:
                print(f"🔄 Attempting recovery with default model: {DEFAULT_MODEL}")
                if switch_model(DEFAULT_MODEL):
                    try:
                        agent_executor = create_agent(CURRENT_MODEL)
                        print("✅ Recovered successfully")
                    except Exception:
                        print("❌ Recovery failed")


if __name__ == "__main__":
    main()


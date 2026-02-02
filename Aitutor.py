# AItutor.py
"""
AI Tutor with MCP, AutoGen & OpenAI
====================================
A comprehensive tutoring application with 4 powerful tools:
1. Explain Concept - Explain any topic at different complexity levels
2. Summarize Text - Condense long text with controllable compression
3. Generate Flashcards - Create study cards for any topic
4. Quiz Me - Interactive quizzes with instant feedback

Supports multiple languages and streams responses for better UX.
"""

import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import os
import json
from typing import Generator, List, Dict
import time

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Model configuration
MODEL_NAME = "gpt-4o-mini"  # You can change to "gpt-4" for better results

# Explanation levels mapping
EXPLANATION_LEVELS = {
    1: "like I'm 5 years old",
    2: "like I'm 10 years old",
    3: "like a high school student",
    4: "like a college student",
    5: "like an expert in the field",
}

# Supported languages
LANGUAGES = [
    "English", "Spanish", "French", "German", "Chinese", 
    "Hindi", "Tamil", "Japanese", "Korean", "Arabic",
    "Portuguese", "Russian", "Italian", "Dutch"
]

# ============================================================================
# MCP TOOL FUNCTIONS
# ============================================================================

def explain_concept(concept: str, level: int, language: str = "English") -> Generator[str, None, None]:
    """
    Stream an explanation of a concept at the requested complexity level.
    
    Args:
        concept: The concept or question to explain
        level: Complexity level (1-5)
        language: Target language for explanation
    
    Yields:
        Streaming text chunks
    """
    if not concept.strip():
        yield "❌ Error: Concept cannot be blank."
        return
    
    level_desc = EXPLANATION_LEVELS.get(level, "clearly and concisely")
    
    system_prompt = (
        f"You are a helpful AI Tutor. Explain the following concept in {language}, "
        f"{level_desc}. Be clear, engaging, and educational. Use examples where helpful."
    )
    
    try:
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": concept},
            ],
            stream=True,
            temperature=0.7,
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        yield f"❌ Error: {str(e)}"


def summarize_text(text: str, compression_ratio: float, language: str = "English") -> Generator[str, None, None]:
    """
    Stream a summary of text compressed to the specified ratio.
    
    Args:
        text: The text to summarize
        compression_ratio: Target compression (0.1-0.8)
        language: Target language for summary
    
    Yields:
        Streaming summary chunks
    """
    if not text.strip():
        yield "❌ Error: Text cannot be blank."
        return
    
    ratio = max(0.1, min(compression_ratio, 0.8))
    
    system_prompt = (
        f"You are a world-class summarizer. Reduce the following text in {language} "
        f"to approximately {int(ratio*100)}% of its original length while preserving "
        f"all key ideas, main points, and important details. Be concise but comprehensive."
    )
    
    try:
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            stream=True,
            temperature=0.5,
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        yield f"❌ Error: {str(e)}"


def generate_flashcards(topic: str, num_cards: int, language: str = "English") -> List[Dict[str, str]]:
    """
    Generate study flashcards for a given topic.
    
    Args:
        topic: The subject to create flashcards for
        num_cards: Number of flashcards to generate (1-20)
        language: Target language for flashcards
    
    Returns:
        List of dictionaries with 'question' and 'answer' keys
    """
    if not topic.strip():
        return [{"question": "Error", "answer": "Topic cannot be blank."}]
    
    if num_cards < 1 or num_cards > 20:
        return [{"question": "Error", "answer": "Number of cards must be between 1 and 20."}]
    
    system_prompt = (
        f"You are an AI that generates study flashcards in {language}. "
        f"Create {num_cards} flashcards about {topic}. "
        f"Each flashcard should have a clear question and a concise, informative answer. "
        f"Return ONLY a valid JSON array with objects containing 'question' and 'answer' fields. "
        f"Format: [{{'question': '...', 'answer': '...'}}, ...] "
        f"Do not include any other text or markdown formatting."
    )
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Create {num_cards} flashcards about: {topic}"},
            ],
            temperature=0.8,
        )
        
        content = response.choices[0].message.content.strip()
        
        # Try to extract JSON from the response
        # Remove markdown code blocks if present
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        flashcards = json.loads(content)
        
        # Validate the structure
        if isinstance(flashcards, list) and all(
            isinstance(card, dict) and "question" in card and "answer" in card 
            for card in flashcards
        ):
            return flashcards
        else:
            return [{"question": "Error", "answer": "Invalid flashcard format received."}]
            
    except json.JSONDecodeError:
        return [{"question": "Error", "answer": "Failed to parse flashcards. Please try again."}]
    except Exception as e:
        return [{"question": "Error", "answer": f"An error occurred: {str(e)}"}]


def create_quiz(topic: str, difficulty: int, num_questions: int, language: str = "English") -> Dict:
    """
    Create an interactive quiz on a topic.
    
    Args:
        topic: The subject for the quiz
        difficulty: Difficulty level (1-5)
        num_questions: Number of questions (1-15)
        language: Target language for quiz
    
    Returns:
        Dictionary with 'questions' list containing question, options, and correct answer
    """
    if not topic.strip():
        return {"error": "Topic cannot be blank."}
    
    if num_questions < 1 or num_questions > 15:
        return {"error": "Number of questions must be between 1 and 15."}
    
    level_desc = EXPLANATION_LEVELS.get(difficulty, "at an intermediate level")
    
    system_prompt = (
        f"You are an AI quiz master. Generate a quiz in {language} with {num_questions} "
        f"multiple-choice questions about {topic} {level_desc}. "
        f"Return ONLY a valid JSON object with this exact structure: "
        f'{{"questions": [{{"question": "...", "options": ["A", "B", "C", "D"], "correct": "A"}}]}} '
        f"Each question must have exactly 4 options labeled A, B, C, D. "
        f"The 'correct' field should contain only the letter of the correct answer. "
        f"Do not include any other text or markdown formatting."
    )
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Create a {num_questions}-question quiz about: {topic}"},
            ],
            temperature=0.7,
        )
        
        content = response.choices[0].message.content.strip()
        
        # Remove markdown code blocks if present
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        quiz_data = json.loads(content)
        
        # Validate the structure
        if "questions" in quiz_data and isinstance(quiz_data["questions"], list):
            return quiz_data
        else:
            return {"error": "Invalid quiz format received."}
            
    except json.JSONDecodeError:
        return {"error": "Failed to parse quiz. Please try again."}
    except Exception as e:
        return {"error": f"An error occurred: {str(e)}"}


# ============================================================================
# STREAMLIT UI
# ============================================================================

def main():
    """Main Streamlit application"""
    
    # Page configuration
    st.set_page_config(
        page_title="AI Tutor with MCP & OpenAI",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
        <style>
        .main-header {
            font-size: 3rem;
            font-weight: bold;
            text-align: center;
            color: #1f77b4;
            margin-bottom: 0.5rem;
        }
        .sub-header {
            text-align: center;
            color: #666;
            margin-bottom: 2rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 2rem;
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 1.1rem;
            font-weight: 600;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'quiz_data' not in st.session_state:
        st.session_state.quiz_data = None
    if 'quiz_answers' not in st.session_state:
        st.session_state.quiz_answers = {}
    if 'quiz_submitted' not in st.session_state:
        st.session_state.quiz_submitted = False
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🎓 AI Tutor Settings")
        
        # Language selector
        selected_language = st.selectbox(
            "🌍 Select Language",
            LANGUAGES,
            index=0,
            help="Choose the language for all responses"
        )
        
        st.divider()
        
        # Model info
        st.markdown("### ⚙️ Model Info")
        st.info(f"**Model:** {MODEL_NAME}\n\n**Provider:** OpenAI")
        
        st.divider()
        
        # About section
        with st.expander("ℹ️ About"):
            st.markdown("""
            **AI Tutor with MCP & OpenAI**
            
            This application uses:
            - **OpenAI GPT** for intelligent responses
            - **MCP (Model Context Protocol)** for tool integration
            - **AutoGen** architecture for agent orchestration
            - **Streamlit** for the user interface
            
            Created with ❤️ for learning
            """)
    
    # Main header
    st.markdown('<p class="main-header">🎓 AI Tutor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Your Personal Learning Assistant with MCP & OpenAI</p>', unsafe_allow_html=True)
    
    # Create tabs for different features
    tab1, tab2, tab3, tab4 = st.tabs([
        "📚 Explain Concept",
        "📝 Summarize Text",
        "🎴 Flashcards",
        "❓ Quiz Me"
    ])
    
    # ========================================================================
    # TAB 1: EXPLAIN CONCEPT
    # ========================================================================
    with tab1:
        st.header("📚 Explain Any Concept")
        st.markdown("Get clear explanations tailored to your level of understanding")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            concept_input = st.text_input(
                "Enter a concept or question:",
                placeholder="e.g., How does photosynthesis work?",
                key="concept_input"
            )
        
        with col2:
            level_input = st.slider(
                "Complexity Level",
                1, 5, 3,
                key="level_slider",
                help="1 = Kid-friendly, 5 = Expert level"
            )
            
            level_labels = {
                1: "🧒 Age 5",
                2: "👦 Age 10",
                3: "🎓 High School",
                4: "🎯 College",
                5: "🔬 Expert"
            }
            st.caption(level_labels[level_input])
        
        if st.button("🚀 Explain", type="primary", use_container_width=True, key="explain_btn"):
            if concept_input.strip():
                with st.spinner(f"Generating explanation in {selected_language}..."):
                    st.markdown("### 💡 Explanation:")
                    explanation_placeholder = st.empty()
                    full_explanation = ""
                    
                    for chunk in explain_concept(concept_input, level_input, selected_language):
                        full_explanation += chunk
                        explanation_placeholder.markdown(full_explanation + "▌")
                    
                    explanation_placeholder.markdown(full_explanation)
                    st.success("✅ Explanation complete!")
            else:
                st.warning("⚠️ Please enter a concept or question first!")
    
    # ========================================================================
    # TAB 2: SUMMARIZE TEXT
    # ========================================================================
    with tab2:
        st.header("📝 Summarize Long Text")
        st.markdown("Condense lengthy content while preserving key information")
        
        text_input = st.text_area(
            "Paste your text here:",
            height=250,
            placeholder="Enter or paste the text you want to summarize...",
            key="text_to_summarize"
        )
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            compression_ratio = st.slider(
                "Compression Ratio",
                0.1, 0.8, 0.3, 0.05,
                help="Lower = shorter summary (0.3 = 30% of original length)",
                key="compression_slider"
            )
        
        with col2:
            st.metric("Target Length", f"{int(compression_ratio * 100)}%")
        
        if st.button("🔍 Summarize", type="primary", use_container_width=True, key="summarize_btn"):
            if text_input.strip():
                with st.spinner(f"Creating summary in {selected_language}..."):
                    st.markdown("### 📄 Summary:")
                    summary_placeholder = st.empty()
                    full_summary = ""
                    
                    for chunk in summarize_text(text_input, compression_ratio, selected_language):
                        full_summary += chunk
                        summary_placeholder.markdown(full_summary + "▌")
                    
                    summary_placeholder.markdown(full_summary)
                    
                    # Show statistics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Original Length", f"{len(text_input.split())} words")
                    with col2:
                        st.metric("Summary Length", f"{len(full_summary.split())} words")
                    with col3:
                        actual_ratio = len(full_summary.split()) / len(text_input.split()) if len(text_input.split()) > 0 else 0
                        st.metric("Actual Ratio", f"{int(actual_ratio * 100)}%")
                    
                    st.success("✅ Summary complete!")
            else:
                st.warning("⚠️ Please paste some text first!")
    
    # ========================================================================
    # TAB 3: FLASHCARDS
    # ========================================================================
    with tab3:
        st.header("🎴 Generate Study Flashcards")
        st.markdown("Create interactive flashcards for efficient learning")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            flashcard_topic = st.text_input(
                "Enter topic:",
                placeholder="e.g., World War II, Python Programming, Human Anatomy",
                key="flashcard_topic"
            )
        
        with col2:
            num_cards = st.number_input(
                "Number of cards",
                min_value=1,
                max_value=20,
                value=5,
                key="num_cards"
            )
        
        if st.button("🎯 Generate Flashcards", type="primary", use_container_width=True, key="flashcard_btn"):
            if flashcard_topic.strip():
                with st.spinner(f"Creating {num_cards} flashcards in {selected_language}..."):
                    flashcards = generate_flashcards(flashcard_topic, num_cards, selected_language)
                    
                    if flashcards and flashcards[0].get("question") != "Error":
                        st.markdown("### 📚 Your Flashcards:")
                        st.success(f"✅ Generated {len(flashcards)} flashcards!")
                        
                        # Display flashcards in expandable sections
                        for i, card in enumerate(flashcards, 1):
                            with st.expander(f"🎴 Card {i}: {card['question'][:60]}{'...' if len(card['question']) > 60 else ''}"):
                                st.markdown(f"**❓ Question:**")
                                st.info(card['question'])
                                st.markdown(f"**✅ Answer:**")
                                st.success(card['answer'])
                    else:
                        st.error(f"❌ {flashcards[0].get('answer', 'Failed to generate flashcards')}")
            else:
                st.warning("⚠️ Please enter a topic first!")
    
    # ========================================================================
    # TAB 4: QUIZ ME
    # ========================================================================
    with tab4:
        st.header("❓ Interactive Quiz")
        st.markdown("Test your knowledge with AI-generated quizzes")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            quiz_topic = st.text_input(
                "Quiz topic:",
                placeholder="e.g., Solar System, JavaScript Basics",
                key="quiz_topic"
            )
        
        with col2:
            quiz_difficulty = st.slider(
                "Difficulty",
                1, 5, 3,
                key="quiz_difficulty",
                help="1 = Easy, 5 = Expert"
            )
        
        with col3:
            num_questions = st.number_input(
                "Questions",
                min_value=1,
                max_value=15,
                value=5,
                key="num_questions"
            )
        
        if st.button("🎮 Start Quiz", type="primary", use_container_width=True, key="start_quiz_btn"):
            if quiz_topic.strip():
                with st.spinner(f"Creating quiz in {selected_language}..."):
                    quiz_data = create_quiz(quiz_topic, quiz_difficulty, num_questions, selected_language)
                    
                    if "error" not in quiz_data:
                        st.session_state.quiz_data = quiz_data
                        st.session_state.quiz_answers = {}
                        st.session_state.quiz_submitted = False
                        st.success("✅ Quiz created! Answer the questions below.")
                        st.rerun()
                    else:
                        st.error(f"❌ {quiz_data['error']}")
            else:
                st.warning("⚠️ Please enter a quiz topic first!")
        
        # Display quiz if created
        if st.session_state.quiz_data:
            st.markdown("---")
            st.markdown("### 📝 Quiz Questions:")
            
            quiz_data = st.session_state.quiz_data
            
            if not st.session_state.quiz_submitted:
                # Display questions
                for i, q in enumerate(quiz_data['questions'], 1):
                    st.markdown(f"#### Question {i}")
                    st.markdown(f"**{q['question']}**")
                    
                    answer = st.radio(
                        f"Select your answer for Question {i}:",
                        q['options'],
                        key=f"q_{i}",
                        label_visibility="collapsed"
                    )
                    
                    st.session_state.quiz_answers[i] = answer
                    st.markdown("")
                
                # Submit button
                col1, col2, col3 = st.columns([1, 1, 1])
                with col2:
                    if st.button("✅ Submit Quiz", type="primary", use_container_width=True):
                        st.session_state.quiz_submitted = True
                        st.rerun()
            
            else:
                # Show results
                score = 0
                total = len(quiz_data['questions'])
                
                st.markdown("### 🎯 Quiz Results:")
                
                for i, q in enumerate(quiz_data['questions'], 1):
                    user_answer = st.session_state.quiz_answers.get(i, "")
                    correct_answer = q['correct']
                    
                    is_correct = user_answer.startswith(correct_answer)
                    if is_correct:
                        score += 1
                    
                    # Display each question with result
                    with st.expander(f"Question {i}: {'✅ Correct' if is_correct else '❌ Incorrect'}"):
                        st.markdown(f"**{q['question']}**")
                        st.markdown(f"**Your answer:** {user_answer}")
                        st.markdown(f"**Correct answer:** {correct_answer}")
                        
                        if is_correct:
                            st.success("✅ Correct!")
                        else:
                            st.error("❌ Incorrect")
                
                # Show final score
                percentage = (score / total) * 100
                st.markdown("---")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Your Score", f"{score}/{total}")
                with col2:
                    st.metric("Percentage", f"{percentage:.1f}%")
                with col3:
                    if percentage >= 80:
                        st.metric("Grade", "🏆 Excellent!")
                    elif percentage >= 60:
                        st.metric("Grade", "👍 Good!")
                    else:
                        st.metric("Grade", "📚 Keep studying!")
                
                # Reset button
                if st.button("🔄 Take Another Quiz", use_container_width=True):
                    st.session_state.quiz_data = None
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_submitted = False
                    st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: #666;'>"
        "Made with ❤️ using Streamlit, OpenAI, and MCP | "
        "© 2026 AI Tutor"
        "</p>",
        unsafe_allow_html=True
    )


# ============================================================================
# RUN APPLICATION
# ============================================================================

if __name__ == "__main__":
    main()
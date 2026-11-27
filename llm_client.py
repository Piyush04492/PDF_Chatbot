"""
LLM Client Module
Provides interfaces and implementations for:
1. Google Gemini (via google-genai SDK)
2. OpenAI (GPT-4o, GPT-4o-mini)
3. Offline Grounded Extractive Synthesizer (runs locally without API keys)
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import re
from vector_store import SearchResult


class BaseLLM(ABC):
    """Abstract interface for LLM response generation."""

    @abstractmethod
    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1000
    ) -> str:
        """Generate response given prompt and system instructions."""
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Provider name."""
        pass


class GeminiLLM(BaseLLM):
    """Google Gemini LLM using google-genai library."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        try:
            from google import genai
            self.client = genai.Client(api_key=api_key)
            self.model = model
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Gemini Client: {e}")

    @property
    def provider_name(self) -> str:
        return f"Google Gemini ({self.model})"

    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1000
    ) -> str:
        try:
            from google.genai import types
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_tokens
            )
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config
            )
            return response.text or "No response generated."
        except Exception as e:
            return f"Gemini API Error: {str(e)}"


class OpenAILLM(BaseLLM):
    """OpenAI LLM provider (e.g. gpt-4o, gpt-4o-mini)."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key)
            self.model = model
        except ImportError:
            raise ImportError("openai is not installed. Run `pip install openai`.")

    @property
    def provider_name(self) -> str:
        return f"OpenAI ({self.model})"

    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1000
    ) -> str:
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return resp.choices[0].message.content or "No response generated."
        except Exception as e:
            return f"OpenAI API Error: {str(e)}"


class OfflineExtractiveLLM(BaseLLM):
    """
    Offline Grounded Extractive Synthesizer.
    Enables instant testing without any external API keys or network connection.
    Implements rule-based grounded synthesis: extracts relevant sentences directly
    from retrieved context, synthesizes key points, and attributes citations strictly.
    """

    def __init__(self, model_name: str = "Local Grounded Synthesizer"):
        self._name = model_name

    @property
    def provider_name(self) -> str:
        return f"Offline Local Synthesizer ({self._name})"

    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1000
    ) -> str:
        # Prompt contains context and user question.
        # Parse context blocks and query from prompt
        context_match = re.search(r"--- CONTEXT START ---\n(.*?)\n--- CONTEXT END ---", prompt, re.DOTALL)
        query_match = re.search(r"QUESTION:\s*(.*)", prompt)

        if not context_match:
            return "No context provided to formulate an answer."

        context_text = context_match.group(1).strip()
        query = query_match.group(1).strip() if query_match else ""

        if not context_text or "No relevant document chunks found" in context_text:
            return "I don't have enough information from the uploaded documents to answer this question. Please upload relevant files or refine your search."

        # Extract context entries
        # Context entries are formatted as: [Doc: ..., Page: X, Chunk: Y] (Score: Z) \n Text
        entries = re.split(r"(Source \[.*?\]:)", context_text)
        parsed_entries = []

        for i in range(1, len(entries), 2):
            header = entries[i].strip()
            body = entries[i+1].strip() if i+1 < len(entries) else ""
            parsed_entries.append((header, body))

        if not parsed_entries:
            # Fallback if custom format
            return f"Based on the provided document context:\n\n{context_text[:500]}..."

        # Query keywords
        stop_words = {"what", "is", "the", "a", "an", "and", "or", "of", "in", "for", "to", "explain", "summarize", "find", "are", "key", "definition"}
        q_words = [w.lower() for w in re.findall(r"\w+", query) if w.lower() not in stop_words]

        # Categorize intent
        q_lower = query.lower()
        is_summary = any(k in q_lower for k in ["summarize", "summary", "overview", "brief"])
        is_findings = any(k in q_lower for k in ["findings", "results", "outcome", "conclusion"])
        is_methodology = any(k in q_lower for k in ["methodology", "method", "approach", "procedure", "pipeline"])
        is_definition = any(k in q_lower for k in ["definition", "define", "what is", "meaning"])
        is_chapter = "chapter" in q_lower

        synthesized_paragraphs = []
        citations_used = []

        for header, body in parsed_entries:
            # Split body into sentences
            sentences = [s.strip() for s in re.split(r"(?<=[.!?]) +", body) if len(s.strip()) > 20]
            matched_sentences = []

            for sent in sentences:
                s_lower = sent.lower()
                matches = sum(1 for w in q_words if w in s_lower)
                if matches > 0:
                    matched_sentences.append((matches, sent))

            # Sort by keyword matches
            matched_sentences.sort(key=lambda x: x[0], reverse=True)

            if matched_sentences:
                top_sent = [s[1] for s in matched_sentences[:3]]
                cite_tag = header.replace("Source ", "").rstrip(":")
                citations_used.append(cite_tag)
                synthesized_paragraphs.append(f"{' '.join(top_sent)} {cite_tag}")
            elif is_summary or is_chapter or is_findings or is_methodology:
                # Use prominent sentence from chunk
                if sentences:
                    cite_tag = header.replace("Source ", "").rstrip(":")
                    citations_used.append(cite_tag)
                    synthesized_paragraphs.append(f"{sentences[0]} {cite_tag}")

        if not synthesized_paragraphs:
            return "Based on the retrieved context, there is insufficient specific mention to answer this question accurately without hallucinating. Please check other sections or expand the search."

        # Format synthesised answer based on detected question style
        out_lines = []
        if is_chapter:
            out_lines.append(f"### Analysis for: *{query}*\n")
            out_lines.append("Here is the explanation synthesized directly from the documented sections:")
        elif is_findings:
            out_lines.append(f"### Key Findings Extracted from Context\n")
        elif is_methodology:
            out_lines.append(f"### Methodology Summary\n")
        elif is_definition:
            out_lines.append(f"### Definition & Core Concept\n")
        else:
            out_lines.append(f"### Answer to: *{query}*\n")

        for idx, para in enumerate(synthesized_paragraphs, 1):
            out_lines.append(f"- {para}")

        out_lines.append("\n**Sources Referenced:** " + ", ".join(dict.fromkeys(citations_used)))
        return "\n\n".join(out_lines)

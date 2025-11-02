"""
Gemini API Client for text prediction
"""
import os
from typing import List, Dict, Optional
import google.generativeai as genai


class GeminiClient:
    """Client for interacting with Gemini API"""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Gemini client

        Args:
            api_key: Gemini API key (if None, reads from environment)
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key not provided. Set GEMINI_API_KEY environment variable.")

        # Configure Gemini
        genai.configure(api_key=self.api_key)

        # Use Gemini 2.0 Flash for fast predictions
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')

        # Generation config for text completion
        self.generation_config = {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 40,
            "max_output_tokens": 150,
        }

    def predict_completion(
        self,
        partial_text: str,
        context_texts: Optional[List[str]] = None,
        num_suggestions: int = 3
    ) -> List[str]:
        """
        Predict text completions based on partial input

        Args:
            partial_text: The partially typed text
            context_texts: List of relevant past texts for context
            num_suggestions: Number of suggestions to generate

        Returns:
            List of predicted completions
        """
        # Build prompt with context
        prompt = self._build_prompt(partial_text, context_texts, num_suggestions)

        try:
            # Generate completions
            response = self.model.generate_content(
                prompt,
                generation_config=self.generation_config
            )

            # Parse response
            suggestions = self._parse_suggestions(response.text, num_suggestions)
            return suggestions

        except Exception as e:
            print(f"Error generating completions: {e}")
            return []

    def _build_prompt(
        self,
        partial_text: str,
        context_texts: Optional[List[str]],
        num_suggestions: int
    ) -> str:
        """Build prompt for Gemini API"""
        prompt = "あなたは入力予測アシスタントです。ユーザーが途中まで入力した文章を完成させてください。\n\n"

        # Add context if available
        if context_texts and len(context_texts) > 0:
            prompt += "参考情報（過去にユーザーが入力した関連文章）:\n"
            for i, text in enumerate(context_texts[:5], 1):  # Limit to 5 context items
                prompt += f"{i}. {text}\n"
            prompt += "\n"

        # Add instruction
        prompt += f"ユーザーの入力（途中）: {partial_text}\n\n"
        prompt += f"この入力から始まる完成した文章を{num_suggestions}通り予測してください。\n"
        prompt += "重要: 入力された部分を含めた完全な文章を出力してください。続きだけではありません。\n"
        prompt += "各予測は簡潔で自然な文章にしてください。\n"
        prompt += "フォーマット: 番号と完成した文章のみを出力してください（説明は不要）。\n\n"
        prompt += "例:\n"
        prompt += "入力: 「今日は」\n"
        prompt += "1. 今日は天気が良いですね。\n"
        prompt += "2. 今日はとても忙しい一日でした。\n"
        prompt += "3. 今日は早めに帰宅します。\n"

        return prompt

    def _parse_suggestions(self, response_text: str, num_suggestions: int) -> List[str]:
        """Parse suggestions from Gemini response"""
        suggestions = []
        lines = response_text.strip().split('\n')

        for line in lines:
            line = line.strip()
            # Look for numbered lines (e.g., "1. suggestion" or "1) suggestion")
            if line and (line[0].isdigit() or line.startswith('-')):
                # Remove numbering and special characters
                text = line
                # Remove leading number, dot, parenthesis, dash
                for char in ['1.', '2.', '3.', '4.', '5.', '1)', '2)', '3)', '4)', '5)', '-', '*']:
                    if text.startswith(char):
                        text = text[len(char):].strip()
                        break

                if text and text not in suggestions:
                    suggestions.append(text)

                if len(suggestions) >= num_suggestions:
                    break

        # If parsing failed, try to split by newlines
        if len(suggestions) == 0 and response_text:
            suggestions = [s.strip() for s in response_text.split('\n') if s.strip()][:num_suggestions]

        return suggestions[:num_suggestions]

    def test_connection(self) -> bool:
        """Test if Gemini API is accessible"""
        try:
            response = self.model.generate_content(
                "こんにちは",
                generation_config={"max_output_tokens": 10}
            )
            return bool(response.text)
        except Exception as e:
            print(f"Connection test failed: {e}")
            return False

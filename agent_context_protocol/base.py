from openai import OpenAI, AsyncOpenAI
import os
import asyncio
from datetime import datetime

# Load environment variables from .env file
# OPENAI CONFIGURATION
api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=api_key)
client_async = AsyncOpenAI(api_key=api_key)

"""
Model Options:
gpt-4o
gpt-4o-mini
o1
"""

model_name = "gpt-4o"


class BaseNode:
    def __init__(self, node_name, system_prompt = None):
        self.node_name = node_name
        self.chat_history = []
        self.system_prompt = system_prompt
        self.date_str = datetime.now().strftime("%b %d, %Y")
        if self.system_prompt:
            self.chat_history.append({"role": "system", "content": self.system_prompt})        

    async def async_generate(self, o1_bool=False):
        self.chat_history.append({"role": "system", "content": f"Btw, Today The Date is: {self.date_str}"}) 
        try:
            if "o1" in model_name or o1_bool:
                task = asyncio.create_task(client_async.chat.completions.create(
                    model="o1",
                    messages=self.chat_history,
                ))
            else:
                task = asyncio.create_task(client_async.chat.completions.create(
                    model=model_name,
                    messages=self.chat_history,
                    temperature=0
                ))

            completion = await task

            output = completion.choices[0].message.content
            self.chat_history.append({"role": "assistant", "content": output})
            return output
        except Exception as e:
            print(f"Error in generate: {str(e)}")
            raise

    def generate(self, o1_bool=False):
        self.chat_history.append({"role": "system", "content": f"Btw, Today The Date is: {self.date_str}"}) 
        if "o1" in model_name or o1_bool:
            completion = client.chat.completions.create(
                model="o1",
                messages=self.chat_history,
            )
        else:
            completion = client.chat.completions.create(
                model=model_name,
                messages=self.chat_history,
                temperature = 0
            )
        output = completion.choices[0].message.content
        self.chat_history.append({"role": "assistant", "content": output})
        return output
    
    def setup(self):
        # Needs To be Implemented
        # self.generate()
        raise NotImplementedError("Subclasses must implement process method")

    async def async_generate_stateless(self, messages, temperature=0, use_reasoner=False):
        """
        Stateless generation: does NOT touch self.chat_history.
        Safe for concurrent use (MCTS candidates, verification, reflexion).
        """
        target_model = "o1" if use_reasoner else model_name
        msgs = messages + [{"role": "system", "content": f"Btw, Today The Date is: {self.date_str}"}]
        try:
            completion = await client_async.chat.completions.create(
                model=target_model,
                messages=msgs,
                temperature=temperature
            )
            return completion.choices[0].message.content
        except Exception as e:
            print(f"Error in stateless generate: {str(e)}")
            raise

    def generate_stateless(self, messages, temperature=0, use_reasoner=False):
        """
        Synchronous stateless generation: does NOT touch self.chat_history.
        """
        target_model = "o1" if use_reasoner else model_name
        msgs = messages + [{"role": "system", "content": f"Btw, Today The Date is: {self.date_str}"}]
        try:
            completion = client.chat.completions.create(
                model=target_model,
                messages=msgs,
                temperature=temperature
            )
            return completion.choices[0].message.content
        except Exception as e:
            print(f"Error in stateless generate: {str(e)}")
            raise

    def communicate(self, query):
        # Needs To be Implemented
        # self.generate()
        raise NotImplementedError("Subclasses must implement process method")
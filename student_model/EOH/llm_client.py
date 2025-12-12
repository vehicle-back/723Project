from openai import OpenAI

client = OpenAI()

def call_gpt(prompt: str, model="gpt-4.1-mini", temp=0.7):
    kwargs = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if not (model.startswith("o1")): 
        kwargs["temperature"] = temp

    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content


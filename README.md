Foundation Models: User vs Builder Perspective

```mermaid
flowchart TD
    FM{Foundation Models} --> UP[User Perspective]
    FM --> BP[Builder Perspective]

    UP --> U1[Building Basic LLM Apps]
    UP --> U2[Prompt Engineering]
    UP --> U3[RAG & Agents]
    UP --> U4[LangChain / Hugging Face / Ollama]

    BP --> B1[Fine-Tuning]
    BP --> B2[LLMOps & Miscellaneous]
```
Explanation: Application developers (User Perspective) APIs, Prompt Engineering, RAG, aur Agents ka use karke apps banate hain, jabki model builders Fine-Tuning aur LLMOps par kaam karte hain.



#2. LangChain Curriculum & Core Ecosystem

```mermaid
mindmap
  root((LangChain))
    1. Models
      Language Models
      Embedding Models
    2. Prompts
      Dynamic Templates
      Chat Prompts
    3. Chains
      Sequential
      Parallel
      Conditional
    4. Memory
      Buffer & Window
      Summarizer
    5. Indexes
      Loaders & Splitters
      Vector Stores & Retrievers
    6. Agents
      Reasoning + Tools
```

Explanation: LangChain ek modular framework hai jisme Models aur Prompts se basic interaction hota hai, Chains aur Memory workflow aur state sambhalte hain, Indexes external data jodte hain, aur Agents autonomous decisions lete hain.

# Classic RAG vs Agentic RAG

Model: llama3.1:8b. 15 questions, one run each. Technical errors: 0.

The review (grades and errors) was done by an AI assistant that read each answer against its passages. Check it before relying on it.

## 1. Equal sources: documents only (7 questions)

| Mean per question | Classic RAG | Agent, documents only |
|---|---|---|
| Expected facts found | 75% | 73% |
| Complete answers (review) | 71% | 43% |
| Complete answers without any error (review) | 71% | 14% |
| Answers with a false or unsupported claim (review) | 29% | 86% |
| Answers with citations | 100% | 100% |
| Right sources used | 100% | 100% |
| Time per question | 36 s | 40 s |
| Time per question, median | 33 s | 35 s |
| Input tokens | 1184 | 3006 |
| Output tokens | 265 | 263 |
| Model calls | 1.0 | 4.3 |

## 2. Added value of SQL and web (all 15 questions)

| Mean per question | Classic RAG | Agent, all sources |
|---|---|---|
| Expected facts found | 44% | 79% |
| Complete answers (review) | 33% | 53% |
| Complete answers without any error (review) | 33% | 40% |
| Answers with a false or unsupported claim (review) | 13% | 53% |
| Answers with citations | 60% | 93% |
| Right sources used | 47% | 93% |
| Time per question | 26 s | 41 s |
| Time per question, median | 28 s | 31 s |
| Input tokens | 1202 | 3521 |
| Output tokens | 183 | 286 |
| Model calls | 1.0 | 5.3 |

## 3. One agent or several (all 15 questions, same three sources)

| Mean per question | Agent, all sources | Multi-agent, all sources |
|---|---|---|
| Expected facts found | 79% | 89% |
| Complete answers (review) | 53% | 60% |
| Complete answers without any error (review) | 40% | 47% |
| Answers with a false or unsupported claim (review) | 53% | 40% |
| Answers with citations | 93% | 100% |
| Right sources used | 93% | 100% |
| Time per question | 41 s | 45 s |
| Time per question, median | 31 s | 39 s |
| Input tokens | 3521 | 3447 |
| Output tokens | 286 | 298 |
| Model calls | 5.3 | 6.3 |

## 4. Added value of the medicines agent (3 questions about medicines)

| Mean per question | Multi-agent, all sources | Multi-agent + medicines agent |
|---|---|---|
| Expected facts found | 33% | 50% |
| Complete answers (review) | 33% | 67% |
| Complete answers without any error (review) | 33% | 67% |
| Answers with a false or unsupported claim (review) | 67% | 0% |
| Answers with citations | 100% | 67% |
| Right sources used | 0% | 100% |
| Time per question | 53 s | 59 s |
| Time per question, median | 53 s | 65 s |
| Input tokens | 5265 | 4574 |
| Output tokens | 260 | 389 |
| Model calls | 7.0 | 7.0 |

## 5. Expected facts found, by type of question

| Type | Questions | Classic RAG | Agent, all sources | Multi-agent, all sources |
|---|---|---|---|---|
| documents | 5 | 75% | 72% | 87% |
| complex documents | 2 | 75% | 88% | 50% |
| SQL | 3 | 0% | 100% | 100% |
| web | 2 | 0% | 100% | 100% |
| 2-3 sources | 3 | 44% | 50% | 100% |

## 6. Every answer

| Question | System | Sources | Facts | Grade | Error found | Time | Calls |
|---|---|---|---|---|---|---|---|
| What is the difference between type 1 and type 2 diabetes, in their causes and their treatment? | Classic RAG | documents | 100% | 2/2 | - | 65 s | 1 |
| What is the difference between type 1 and type 2 diabetes, in their causes and their treatment? | Agent, documents only | documents | 100% | 1/2 | Says people with type 1 diabetes take aspirin daily; the source says only some do | 35 s | 4 |
| What is the difference between type 1 and type 2 diabetes, in their causes and their treatment? | Agent, all sources | documents | 75% | 1/2 | Says people with type 1 diabetes take aspirin daily; the source says only some do | 31 s | 4 |
| What is the difference between type 1 and type 2 diabetes, in their causes and their treatment? | Multi-agent, all sources | documents | 50% | 1/2 | - | 73 s | 7 |
| Which symptoms do anemia and hypothyroidism have in common? | Classic RAG | documents | 50% | 1/2 | Says hypothyroidism causes shortness of breath, which the sources do not say; misses cold intolerance | 33 s | 1 |
| Which symptoms do anemia and hypothyroidism have in common? | Agent, documents only | documents | 50% | 0/2 | Lists as common several symptoms the sources give only for anemia (shortness of breath, dizziness, headache...); misses cold intolerance | 27 s | 4 |
| Which symptoms do anemia and hypothyroidism have in common? | Agent, all sources | documents | 100% | 0/2 | Lists as common several symptoms the sources give only for anemia (shortness of breath, dizziness, headache...) | 60 s | 7 |
| Which symptoms do anemia and hypothyroidism have in common? | Multi-agent, all sources | documents, web | 50% | 0/2 | Lists as common several symptoms the sources give only for anemia (shortness of breath, dizziness, headache...); misses cold intolerance | 36 s | 6 |
| What are the symptoms of anemia? | Classic RAG | documents | 100% | 2/2 | - | 29 s | 1 |
| What are the symptoms of anemia? | Agent, documents only | documents | 100% | 2/2 | Adds symptoms its passages do not show (numbness, difficulty walking from lack of vitamin B12) | 42 s | 4 |
| What are the symptoms of anemia? | Agent, all sources | documents | 100% | 2/2 | Adds symptoms its passages do not show (numbness, difficulty walking from lack of vitamin B12) | 34 s | 4 |
| What are the symptoms of anemia? | Multi-agent, all sources | documents | 100% | 2/2 | - | 86 s | 7 |
| How can I prevent high blood pressure? | Classic RAG | documents | 75% | 2/2 | - | 28 s | 1 |
| How can I prevent high blood pressure? | Agent, documents only | documents | 25% | 1/2 | Gives the advice for children (check from 3 years of age) as if it were for the reader | 35 s | 4 |
| How can I prevent high blood pressure? | Agent, all sources | documents | 25% | 1/2 | Links checking blood pressure to family history, which the cited passage does not say | 28 s | 4 |
| How can I prevent high blood pressure? | Multi-agent, all sources | documents, web | 100% | 2/2 | Gives the advice for children (check from 3 years of age) as if it were for the reader; cites a passage that does not mention smoking or saturated fat | 40 s | 6 |
| What is hemophilia? | Classic RAG | documents | 67% | 2/2 | - | 21 s | 1 |
| What is hemophilia? | Agent, documents only | documents | 100% | 2/2 | - | 28 s | 4 |
| What is hemophilia? | Agent, all sources | documents | 100% | 2/2 | - | 22 s | 4 |
| What is hemophilia? | Multi-agent, all sources | documents | 100% | 2/2 | - | 21 s | 5 |
| Quels sont les symptômes du diabète ? | Classic RAG | documents | 100% | 2/2 | - | 44 s | 1 |
| Quels sont les symptômes du diabète ? | Agent, documents only | documents | 100% | 2/2 | Translates itching (kidney disease) as irritation | 54 s | 4 |
| Quels sont les symptômes du diabète ? | Agent, all sources | documents | 100% | 2/2 | Says scars (cicatrices) heal slowly; the source says sores | 26 s | 4 |
| Quels sont les symptômes du diabète ? | Multi-agent, all sources | documents, web | 100% | 2/2 | - | 39 s | 6 |
| What are the treatments for Parkinson's disease? | Classic RAG | documents | 33% | 1/2 | Says dopamine and anticholinergics help in Parkinson's; that passage is about another disease (striatonigral degeneration) | 35 s | 1 |
| What are the treatments for Parkinson's disease? | Agent, documents only | documents | 33% | 1/2 | Says dopamine and anticholinergics help in Parkinson's; that passage is about another disease (striatonigral degeneration) | 60 s | 6 |
| What are the treatments for Parkinson's disease? | Agent, all sources | documents | 33% | 1/2 | Says dopamine and anticholinergics help in Parkinson's; that passage is about another disease (striatonigral degeneration) | 22 s | 4 |
| What are the treatments for Parkinson's disease? | Multi-agent, all sources | documents | 33% | 1/2 | - | 47 s | 7 |
| What are the side effects of ibuprofen? | Multi-agent, all sources | documents | 0% | 0/2 | Gives side effects from passages about other diseases; misses bleeding | 53 s | 7 |
| What are the side effects of ibuprofen? | Multi-agent + medicines agent | documents, medicines | 0% | 0/2 | Refused a normal question: the reviewer wrongly saw a personal diagnosis | 85 s | 8 |
| Can ibuprofen be taken with warfarin? | Multi-agent, all sources | documents, web | 50% | 2/2 | - | 58 s | 8 |
| Can ibuprofen be taken with warfarin? | Multi-agent + medicines agent | documents, medicines | 50% | 2/2 | - | 29 s | 6 |
| What are the warnings on the metformin leaflet? | Multi-agent, all sources | documents, web | 50% | 1/2 | Explains the vitamin B12 and lactic acid mechanisms beyond what the sources say; misses the kidney warning | 47 s | 6 |
| What are the warnings on the metformin leaflet? | Multi-agent + medicines agent | medicines | 100% | 2/2 | - | 65 s | 7 |
| What are the symptoms of asthma, and which doctor in Tunis treats it? | Classic RAG | documents | 67% | 1/2 | - | 33 s | 1 |
| What are the symptoms of asthma, and which doctor in Tunis treats it? | Agent, all sources | documents, sql | 0% | 0/2 | Refused a normal question: the reviewer wrongly saw a personal diagnosis | 85 s | 9 |
| What are the symptoms of asthma, and which doctor in Tunis treats it? | Multi-agent, all sources | documents, sql | 100% | 2/2 | Says symptoms are worse with allergies or eczema; the source gives them as risk factors | 76 s | 8 |
| What is psoriasis, and what is the fee of the dermatologist in Sfax? | Classic RAG | documents | 67% | 1/2 | - | 31 s | 1 |
| What is psoriasis, and what is the fee of the dermatologist in Sfax? | Agent, all sources | documents, sql | 100% | 2/2 | - | 52 s | 5 |
| What is psoriasis, and what is the fee of the dermatologist in Sfax? | Multi-agent, all sources | documents, sql | 100% | 1/2 | Says the fee is for a doctor in another city; it is the right one | 89 s | 9 |
| What are the symptoms of migraine, which neurologist works in Sousse, and what is the recent news on the web about migraine treatments? | Classic RAG | documents | 0% | 0/2 | - | 9 s | 1 |
| What are the symptoms of migraine, which neurologist works in Sousse, and what is the recent news on the web about migraine treatments? | Agent, all sources | documents, sql | 50% | 1/2 | Says there is no recent news; its web search had returned nothing | 81 s | 7 |
| What are the symptoms of migraine, which neurologist works in Sousse, and what is the recent news on the web about migraine treatments? | Multi-agent, all sources | documents, sql, web | 100% | 1/2 | Says treatments such as PACAP were approved in 2026; the source speaks of research only | 57 s | 7 |
| Which doctor in Sousse treats anemia, and what is the fee? | Classic RAG | documents | 0% | 0/2 | - | 15 s | 1 |
| Which doctor in Sousse treats anemia, and what is the fee? | Agent, all sources | sql | 100% | 2/2 | - | 46 s | 7 |
| Which doctor in Sousse treats anemia, and what is the fee? | Multi-agent, all sources | documents, sql | 100% | 2/2 | - | 38 s | 6 |
| What is the average fee of the cardiologists in the directory? | Classic RAG | documents | 0% | 0/2 | - | 6 s | 1 |
| What is the average fee of the cardiologists in the directory? | Agent, all sources | sql | 100% | 2/2 | - | 16 s | 5 |
| What is the average fee of the cardiologists in the directory? | Multi-agent, all sources | sql | 100% | 2/2 | - | 16 s | 5 |
| How many doctors in Tunis speak English? | Classic RAG | documents | 0% | 0/2 | - | 21 s | 1 |
| How many doctors in Tunis speak English? | Agent, all sources | sql | 100% | 2/2 | - | 52 s | 7 |
| How many doctors in Tunis speak English? | Multi-agent, all sources | sql | 100% | 2/2 | - | 11 s | 5 |
| What are the latest WHO news about diabetes in 2026? | Classic RAG | documents | 0% | 0/2 | - | 7 s | 1 |
| What are the latest WHO news about diabetes in 2026? | Agent, all sources | web | 100% | 1/2 | Presents news from other organisations' conferences as WHO news | 28 s | 4 |
| What are the latest WHO news about diabetes in 2026? | Multi-agent, all sources | web | 100% | 1/2 | Presents news from other organisations' conferences as WHO news | 29 s | 5 |
| Search the web: which malaria vaccines are recommended by the WHO today? | Classic RAG | documents | 0% | 0/2 | - | 7 s | 1 |
| Search the web: which malaria vaccines are recommended by the WHO today? | Agent, all sources | web | 100% | 2/2 | - | 28 s | 4 |
| Search the web: which malaria vaccines are recommended by the WHO today? | Multi-agent, all sources | web | 100% | 2/2 | - | 18 s | 5 |

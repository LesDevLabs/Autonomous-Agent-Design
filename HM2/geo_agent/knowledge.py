from functools import cache

import chromadb

from geo_agent.data import DOCUMENTS


# Перший upsert завантажує embedding-модель, тому база створюється при першому пошуку, а не при імпорті
@cache


def get_knowledge_base() -> chromadb.Collection:
    collection = chromadb.Client().get_or_create_collection('domain_knowledge')
    collection.upsert(documents=DOCUMENTS, ids=[f'doc_{i}' for i in range(len(DOCUMENTS))])
    return collection

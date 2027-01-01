---
title: "Four letters that break search: the Turkish i in RAG tools"
date: 2027-01-01
tags: ["turkish", "nlp", "search", "rag"]
type: post
---

Search for "istanbul" in an English-minded search tool and it may not find "İstanbul". I looked at
how three popular open-source AI tools handle this. All three had a version of the same bug.

## The problem in one minute

English has one letter i. Turkish has two:

| Small | Capital |
|---|---|
| i | İ |
| ı | I |

Most software lower-cases text before it compares words. For Turkish, the usual rule goes wrong in
two ways:

```python
>>> "İ".lower() == "i"
False
>>> len("İ".lower())
2
>>> "KAPI".lower() == "kapı"
False
```

- `İ` becomes two characters: an `i` and an invisible combining dot.
- `I` becomes `i`, but in Turkish its small letter is `ı`.

Nothing crashes. The search returns fewer results, and nobody is told.

## Why it matters for RAG

A RAG system first searches your documents and then lets a language model answer from what it found.
If the search misses the right page, the model answers without it. Turkish headings are often in
capitals, and that is where these letters appear.

## What I found

**Haystack.** Its in-memory keyword search lower-cased the query and the document the same way, but
`İstanbul` kept the extra dot. The query `istanbul` returned nothing. The fix is to drop that dot
after lower-casing. ([pull request](https://github.com/deepset-ai/haystack/pull/14550), in review)

**RAGFlow.** Its tokenizer, the part that cuts text into words, split the word at the letter. `İZMİR` was stored as the
pieces `İ zm İ r`, while the query asked for `izmir`. The fix is to replace `İ` before the text is
cut. Documents that are already stored must be read again.
([pull request](https://github.com/infiniflow/ragflow/pull/24659), in review)

**context-mode.** This one was about the other pair. The query `kapı` ("door") did not find
`KAPI AÇIK` ("door open"). I reported it, and the maintainer fixed it by also searching the other
spellings of the word. The stored data did not have to change.
([issue](https://github.com/mksglu/context-mode/issues/1677), fixed, waiting for a release)

## Two letters, two kinds of fix

- **`İ` is easy.** Turning it into `i` is almost always right, whatever the language.
- **`I` is hard.** In Turkish it means `ı`, in English it means `i`. A tool that does not know the
  language cannot pick one. Searching for both spellings is a good answer. It has a cost: `sınır`
  ("border") then also finds `sinir` ("nerve").

## Test your own search

Store these texts and run the queries. Each query should find its text.

| Text | Query |
|---|---|
| İstanbul | istanbul |
| SİPARİŞ İPTALİ | sipariş |
| KAPI AÇIK | kapı |
| sıcaklık | SICAKLIK |

If one of them finds nothing, your Turkish users are missing results too.

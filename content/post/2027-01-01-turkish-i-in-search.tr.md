---
title: "Aramayı bozan dört harf: RAG araçlarında Türkçe i"
date: 2027-01-01
tags: ["turkish", "nlp", "search", "rag"]
type: post
---

İngilizceye göre yazılmış bir arama aracında "istanbul" diye ararsanız "İstanbul" geçen metni
bulamayabilirsiniz. Yaygın kullanılan üç açık kaynaklı yapay zekâ aracının bu durumu nasıl
işlediğine baktım. Üçünde de aynı hatanın bir türü vardı.

## Bir dakikada sorun

İngilizcede tek bir i harfi var. Türkçede iki tane:

| Küçük | Büyük |
|---|---|
| i | İ |
| ı | I |

Yazılımların çoğu kelimeleri karşılaştırmadan önce metni küçük harfe çevirir. Bu alışılmış kural
Türkçede iki yerde yanlış sonuç verir:

```python
>>> "İ".lower() == "i"
False
>>> len("İ".lower())
2
>>> "KAPI".lower() == "kapı"
False
```

- `İ` iki karaktere dönüşür: bir `i` ve görünmeyen bir nokta işareti.
- `I` harfi `i` olur, oysa Türkçede küçüğü `ı`'dır.

Hiçbir şey çökmez. Arama daha az sonuç döndürür ve bunu kimse fark etmez.

## RAG için neden önemli

RAG sistemi önce belgelerinizde arama yapar, sonra bir dil modeline bulduklarından yola çıkarak
cevap verdirir. Arama doğru sayfayı kaçırırsa model o sayfa olmadan cevap verir. Türkçe başlıklar
çoğu zaman büyük harfle yazılır ve bu harfler tam da orada karşımıza çıkar.

## Ne buldum

**Haystack.** Bellekte çalışan anahtar kelime araması, sorguyu da belgeyi de aynı şekilde küçük
harfe çeviriyordu, ama `İstanbul` kelimesinde o fazladan nokta kalıyordu. `istanbul` sorgusu hiçbir
şey bulmuyordu. Çözüm, küçük harfe çevirdikten sonra bu noktayı silmek.
([pull request](https://github.com/deepset-ai/haystack/pull/14550), inceleniyor)

**RAGFlow.** Metni kelimelere ayıran bölüm, kelimeyi bu harften bölüyordu. `İZMİR`, `İ zm İ r`
parçaları olarak saklanıyor, sorgu ise `izmir` arıyordu. Çözüm, metin bölünmeden önce `İ` harfini
değiştirmek. Daha önce kaydedilmiş belgelerin yeniden okunması gerekiyor.
([pull request](https://github.com/infiniflow/ragflow/pull/24659), inceleniyor)

**context-mode.** Buradaki sorun öbür harf çiftiyle ilgiliydi. `kapı` sorgusu `KAPI AÇIK` metnini
bulmuyordu. Hatayı bildirdim, projenin sahibi de kelimenin öbür yazılışlarını da arayarak düzeltti.
Kaydedilmiş verinin değişmesi gerekmedi.
([issue](https://github.com/mksglu/context-mode/issues/1677), düzeltildi, yeni sürüm bekleniyor)

## İki harf, iki tür çözüm

- **`İ` kolay.** Onu `i` yapmak, dil ne olursa olsun neredeyse her zaman doğrudur.
- **`I` zor.** Türkçede `ı` demektir, İngilizcede `i`. Dili bilmeyen bir araç hangisini seçeceğini
  bilemez. İki yazılışı birden aramak iyi bir çözüm. Bedeli de var: `sınır` araması bu durumda
  `sinir` kelimesini de bulur.

## Kendi aramanızı deneyin

Bu metinleri kaydedin ve sorguları çalıştırın. Her sorgu kendi metnini bulmalı.

| Metin | Sorgu |
|---|---|
| İstanbul | istanbul |
| SİPARİŞ İPTALİ | sipariş |
| KAPI AÇIK | kapı |
| sıcaklık | SICAKLIK |

Bunlardan biri bir şey bulmuyorsa, Türkçe kullanıcılarınız da sonuç kaçırıyor demektir.

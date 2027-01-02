---
title: "Building a Turkish stemmer in Rust: from 34% to 83%"
date: 2027-01-02
tags: ["turkish", "nlp", "search", "rust"]
type: post
---

A stemmer cuts the endings off a word, so that `evler` ("houses") and `evde` ("at home") both
become `ev` ("house"). Search engines use one so that a query finds every form of a word. I am
writing one for Turkish, in Rust. It is called [Öz](https://github.com/oz-stemmer/oz), which means
"core" in Turkish.

On the first outside test, the first version found the right stem for 34% of words. On a fresh
test set that was never used to choose anything, it now finds it for 83%. This post is about how
I measured that, what moved the number, why I needed a second test set, and what the tests
still cannot tell.

## Why Turkish is hard

Turkish builds words by adding one suffix after another. `kitaplardan` ("from the books") is
`kitap` + `lar` + `dan`: book, plural, "from". A stemmer has to take these off in the right
order. Three things make it harder:

- **Suffixes change their vowels** to match the word: `evler`, but `kitaplar`.
- **The last letter of the word can change.** `kitap` becomes `kitabı`, so the stemmer must put
  the `p` back.
- **Many words only look like they end in a suffix.** `trafik` ("traffic") is a whole word, not
  `trafi` + `k`.

## The first honest test: 34%

I started with my own test set: 218 word and stem pairs. The first version got 71% of them right.
Then I built a test from text I had not written.

The Universal Dependencies project publishes collections of sentences (treebanks) in which people
marked the dictionary form, the lemma, of every word. I took the test part of eight Turkish
treebanks: 17,895 different words from real sentences. A stem counts as right when it equals
the lemma.

| Stemmer | Right stems |
|---|---|
| Word returned unchanged | 22.6% |
| Snowball, the usual open-source Turkish stemmer | 50.7% |
| Öz, first version | 33.9% |

On running text, where common words count as often as they appear, the first version was worse
than doing nothing: 45.4% against 49.6% for returning every word unchanged. It cut words that
needed no cut: `çok` ("very") became `ço`, `iyi` ("good") became `i`, and `trafik` became
`trafi`.

My own set said 71%. The outside set said 34%. I had written the rules while looking at my own
218 pairs, so they fitted those words and not much else.

## What moved the number

Each row adds one change to the row above it. The numbers are on this older test set, the same
17,895 words, in the default mode. The set was later used to help choose changes (see the next
section), so the table shows progress, not the final score.

| Change | Right stems on the older set |
|---|---|
| First version: suffix rules only | 33.9% |
| A built-in list of known roots | 76.0% |
| Grammar rules for where a word can be cut | 76.8% |
| A root list from openly licensed word files | 78.0% |
| Missing suffixes, irregular forms and loanword marks | 85.8% |
| A second round of fixes, chosen on the training and development files | 86.4% |

**A list of known roots did most of the work.** Rules alone cannot know that `trafik` is a whole
word. With a list of about 33,000 roots, Öz removes suffixes only until it reaches a word it
knows, and then it stops. So `trafik` and `ankara` stay whole, and `şehre` ("to the city") gives
`şehir`, with its dropped vowel put back. This one change took the score from 33.9% to 76.0%.

**Grammar rules helped less.** Some cuts are impossible in Turkish. For example, the short ending
`-k` ("we") only comes after the past tense or the "if" form, as in `geldik` ("we came"). So
`trafik` cannot be `trafi` + `k`. I wrote thirteen rules like this. Without the root list they
raised the score from 33.9% to 39.2%. With the list they added only 0.8 points, because the list
already answers for most words.

**A root list with clear licences.** The first list came from the Zemberek project, which
publishes it under the Apache 2.0 licence. About 95% of the headwords in its main file also
appear in the dictionary of the Turkish Language Association. Any full Turkish word list
overlaps that dictionary, and the new one does too. The difference is that the authors of the
new sources put a licence on the word files themselves. The new list comes from two tools:
Google's turkish-morphology (Apache 2.0) and TRmorph (MIT). I added about 650 well-known names
from Wikidata (CC0), such as `türkiye` and `bursa`. The new list has about 82,500 roots, most of
them verbs built by rule. My rule was to switch if it lost about 1 point or less. It lost
nothing: 78.0% against 76.8%. No choice for this list was made on the test part of the
treebanks. I looked at its score there twice: once for a first draft and once at the end.

**Missing suffixes, one at a time.** The next step added forms the suffix table did not know,
such as the one in `olduğu` ("that it is") and in `yapabilir` ("can do"). It added a table of
201 irregular forms: `bana` ("to me") gives `ben` ("I"), `diyor` ("says") gives `de`. It also
marked 546 roots, most of them loanwords, that take front-vowel suffixes against the usual rule,
such as `saat` ("hour") in `saatte`. There were 23 proposed additions. Each went in alone and was
measured on other sentences: the training and development parts of the BOUN treebank, 27,672
words. An addition stayed only if it fixed clearly more words than it broke, and I read the
changed words. 22 stayed. The one I dropped made BOUN 6 words better but another treebank 5 words
worse.

**A second round, chosen only on the training and development files.** It fixed groups of errors that were
still left. `futbolcunun` ("the footballer's") now gives `futbolcu`, not `futbolç`, and
`içinde` ("inside") gives `iç`. Every rule in this round was chosen on the training and
development files of three treebanks. Both test sets were only scored at the end.

## Why I needed a second test set

By then the older test set was no longer new. The suffix additions were measured on other
sentences, but the candidates came from a study that had sorted this set's errors and estimated
what each one would gain on it. So I made a second test set and sealed it: 5,800 different words
from the test file of UD_Turkish-ULU, a treebank that no earlier work on Öz had used. No rule or
word list was chosen with it in view. Nobody reads its wrong words. So far it has been scored three
times: once when it was made (82.0%), and twice at the end of the second round, before and after
a review fix (82.7% both times). Nothing was changed because of these scores. It now gives the headline number. The older set only checks that a change did
not make things worse.

## Where it stands now

Öz has two modes. The default mode stops at the first word it knows. The aggressive mode also
removes endings that make new words, such as `-li` ("with"), so `evli` ("married") gives `ev`.

On the fresh test set of 5,800 words:

| Stemmer | Right stems (95% interval) | Running words |
|---|---|---|
| Word returned unchanged | 20.2% (18.8 to 21.7) | 45.5% |
| Snowball | 45.9% (43.4 to 48.5) | 54.5% |
| **Öz** | **82.7% (81.3 to 84.0)** | **89.3%** |
| Öz, aggressive mode | 81.9% (80.5 to 83.3) | 89.0% |

- Öz is 36.8 points above Snowball (95% interval 33.9 to 39.5).
- This is lower than on the older set, where Öz now gets 86.4%. The older set may flatter Öz a
  little. But the drop may also come from different text or a different way of marking lemmas,
  and the fresh set cannot say how much each adds.
- On the older set, verbs show the biggest gap: Öz gets 83.0% of them right, Snowball 14.5%.
- The 95% intervals come from drawing the test words again at random, 1,000 times. All forms of
  one word are drawn together, because they tend to be right or wrong together. This makes the
  intervals wider, and more honest.

**In search the gap is much smaller.** I plugged Öz into Tantivy, a search engine written in
Rust, and tested it on the Turkish part of WebFAQ: 10,000 questions and 144,846 answers from
Turkish websites. The score is nDCG@10. It shows how high the right answer appears in the first
10 results, and 1 is best.

| Search setup | nDCG@10 |
|---|---|
| No stemming | 0.475 |
| Snowball | 0.535 |
| Öz | 0.552 |
| Öz, aggressive mode | 0.558 |

Both stemmers help a lot. Öz is a little ahead of Snowball: the aggressive mode is +0.023
(95% interval +0.018 to +0.027). These search numbers were measured before the last two rounds
of changes, when Öz scored 78.0% on the older test set. They have not been measured again yet.

**Speed.** On one core of an Apple M1, the command-line tool stems about 494,000 words per second
in the default mode. I measured it five times on one million words; this is the middle result.
This was before the second round, which adds about 1% more processor time.

## What is still wrong

The counts below are from the older test set, because nobody reads the wrong words of the fresh
set.

- **Words with two readings.** Öz does not know how common a word is, so it cannot choose
  between readings. `sudan` stays as the country Sudan, not `su` ("water") + "from". `verdi`
  ("gave") stays whole, because the root list also has a rare noun `verdi`. And `yarıyor` can
  come from `yara` ("be useful") or `yar` ("split"); Öz picks `yar`.
- **Stems that are too long.** This is the largest group of errors left: 1,044 words. Many are
  verb forms that the list also has as words (`verdi`, `girdi`, `eder`), and fixed phrases with
  a case ending (`genelde`, "in general").
- **Words that should be left alone.** 571 words that are already a lemma still lose letters.
- **Adverbs.** The open list does worse on adverbs than the Zemberek list: 73.6% against 79.7%.
  Zemberek lists fixed forms such as `günlerce` ("for days") and `usulca` ("quietly") as words of
  their own. The open sources do not, so Öz cuts `günlerce` to `gün`.

## What the tests can and cannot tell

They can compare stemmers on the same real text, with dictionary forms, from nine different
treebanks. They cannot tell everything:

- **The fresh set's sentences are new, but most of its words are not.** About 3 in 4 of its words
  also occur in the text the rules were tuned on.
- **It is not clear how the fresh set's lemmas were made.** The treebank's own notes say both
  "automatic conversion" and "marked by hand". A hand check of 100 words from the same treebank
  found 3 wrong lemmas. On the older set it found 6. So no stemmer can reach 100%.
- **The older set is no longer new.** The grammar rules were kept or dropped partly by their
  score on it, and the suffix additions came from a study of its errors. So its 86.4% may flatter
  Öz a little.
- **Both favour Öz over Snowball.** They ask for the dictionary form. Snowball does not try to
  give one; it only tries to give related words the same stem, which is enough for search. The
  search test is the fairer comparison, and there the gap is small.
- **The lists and the treebanks may share a source.** The tools the root lists come from may also
  have helped to make the treebank lemmas. I have not checked this. If they did, the numbers are
  flattered.
- **Names are left out.** The tests skip proper nouns, because their lemmas keep the capital
  letter and the apostrophe (`Ankara'da`).
- **The treebanks disagree on derived words.** BOUN keeps `güçlü` ("strong") whole, while Penn
  often cuts it to `güç` ("strength").

## What I learned

1. **Test on text you did not write, and do it early.** My own set said 71%. The outside set said
   34%.
2. **Data beat clever rules.** A list of known roots did far more than thirteen grammar rules.
3. **Keep a change only if the numbers say so, on text that is not the test set.**
4. **A test set wears out.** Once you have read its errors, it cannot give the headline number any
   more. Make a new one, seal it, and write down every time you score it.

## Try it

Öz is at an early stage. It is not on PyPI, npm or crates.io yet, so you build it from source:

```bash
git clone https://github.com/oz-stemmer/oz && cd oz
cargo build --release -p oz-cli
echo "kitaplardan" | target/release/oz   # kitap
```

It also comes with a Python package, a Node.js module, a WebAssembly build and a token filter for
Tantivy. All of them build from source. The [README](https://github.com/oz-stemmer/oz) shows how,
and how to run the accuracy tests yourself.

Stemming comes after lower-casing, and Turkish lower-casing has its own trap. I wrote about it in
[Four letters that break search](/post/2027-01-01-turkish-i-in-search/).

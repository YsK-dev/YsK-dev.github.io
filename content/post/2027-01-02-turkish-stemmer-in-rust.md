---
title: "Building a Turkish stemmer in Rust: from 34% to 86%"
date: 2027-01-02
tags: ["turkish", "nlp", "search", "rust"]
type: post
---

A stemmer cuts the endings off a word, so that `evler` ("houses") and `evde` ("at home") both
become `ev` ("house"). Search engines use one so that a query finds every form of a word. I am
writing one for Turkish, in Rust. It is called [Öz](https://github.com/oz-stemmer/oz), which means
"core" in Turkish.

On real text, the first version found the right stem for 34% of words. It now finds it for 86%.
This post is about how I measured that, what moved the number, and what the test still cannot
tell.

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

Each row adds one change to the row above it. The numbers are on the same 17,895 words, in the
default mode.

| Change | Right stems |
|---|---|
| First version: suffix rules only | 33.9% |
| A built-in list of known roots | 76.0% |
| Grammar rules for where a word can be cut | 76.8% |
| A root list from openly licensed word files | 78.0% |
| Missing suffixes, irregular forms and loanword marks | 85.8% |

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
Google's turkish-morphology (Apache 2.0) and TRmorph (MIT). I added about 650 well-known names from
Wikidata (CC0), such as `türkiye` and `bursa`. The new list has about 82,500 roots, most of them
verbs built by rule. My rule was to switch if it lost about 1 point or less. It lost nothing:
78.0% against 76.8%. No choice for this list was made on the test part of the treebanks. I looked
at its score there twice: once for a first draft and once at the end.

**Missing suffixes, one at a time.** The last step added forms the suffix table did not know,
such as the one in `olduğu` ("that it is") and in `yapabilir` ("can do"). It added a table of
201 irregular forms: `bana` ("to me") gives `ben` ("I"), `diyor` ("says") gives `de`. It also
marked 546 roots, most of them loanwords, that take front-vowel suffixes against the usual rule,
such as `saat` ("hour") in `saatte`. There were 23 proposed additions. Each went in alone and was
measured on other sentences: the training and development parts of the BOUN treebank, 27,672
words. An addition stayed only if it fixed clearly more words than it broke, and I read the
changed words. 22 stayed. The one I dropped made BOUN 6 words better but another treebank 5 words
worse.

## Where it stands now

On the same 17,895 words:

| Stemmer | Right stems (95% interval) | Running words |
|---|---|---|
| Word returned unchanged | 22.6% (21.4 to 24.0) | 49.6% |
| Snowball | 50.7% (48.5 to 53.3) | 60.2% |
| **Öz** | **85.8% (84.9 to 86.7)** | **92.8%** |

- Öz is ahead of Snowball in all eight treebanks, by 32.5 to 41.5 points.
- Verbs show the biggest gap: Öz gets 82.8% of them right, Snowball 14.5%.
- The 95% intervals come from drawing the test words again at random, 1,000 times. All forms of
  one word are drawn together, because they tend to be right or wrong together. This makes the
  intervals wider, and more honest.

**In search the gap is much smaller.** I plugged Öz into Tantivy, a search engine written in
Rust, and tested it on the Turkish part of WebFAQ: 10,000 questions and 144,846 answers from
Turkish websites. The score is nDCG@10. It shows how high the right answer appears in the first
10 results, and 1 is best. Öz has two modes. The aggressive mode also removes endings that make
new words, such as `-li` ("with"), so `evli` ("married") gives `ev`.

| Search setup | nDCG@10 |
|---|---|
| No stemming | 0.475 |
| Snowball | 0.535 |
| Öz | 0.552 |
| Öz, aggressive mode | 0.558 |

Both stemmers help a lot. Öz is a little ahead of Snowball: the aggressive mode is +0.023
(95% interval +0.018 to +0.027). These search numbers were measured one step earlier, before the
last suffix additions, when Öz scored 78.0% on the test above. They have not been measured again
yet.

**Speed.** On one core of an Apple M1, the command-line tool stems about 494,000 words per second
in the default mode. I measured it five times on one million words; this is the middle result.

## What is still wrong

- **Words with two readings.** Öz does not know how common a word is, so it cannot choose
  between readings. `sudan` stays as the country Sudan, not `su` ("water") + "from". `verdi`
  ("gave") stays whole, because the root list also has a rare noun `verdi`.
- **Stems that are too long.** This is the largest group of errors left: 1,094 words. Many are
  verb forms that the list also has as words (`verdi`, `girdi`, `eder`), and fixed phrases with
  a case ending (`genelde`, "in general").
- **Suffixes still missing.** The ending `-ci` and its other forms name a person who does
  something (`futbolcu`, "footballer"). Öz does not handle it when the list lacks the word, so
  `futbolcunun` ("the footballer's") gives `futbolç`.
- **Words that should be left alone.** 614 words that are already a lemma still lose letters.
- **Adverbs.** The open list does worse on adverbs than the Zemberek list: 73.6% against 79.7%.
  Zemberek lists fixed forms such as `günlerce` ("for days") and `usulca` ("quietly") as words of
  their own. The open sources do not, so Öz cuts `günlerce` to `gün`.

## What the test can and cannot tell

It can compare stemmers on the same real text, marked by people, from eight different sources.
It cannot tell everything:

- **The test set is no longer new.** The root lists were chosen on other sentences. But the
  grammar rules were kept or dropped partly by their score on this test set. And the last
  suffixes came from a study that had sorted this set's errors and estimated what each addition
  would gain on it. So 85.8% may flatter Öz a little. The next round needs a fresh test set that
  nobody has looked at.
- **The answers are not perfect.** I checked 100 words by hand and found 6 wrong lemmas. So no
  stemmer can reach 100% here.
- **It favours Öz over Snowball.** It asks for the dictionary form. Snowball does not try to give
  one; it only tries to give related words the same stem, which is enough for search. The search
  test is the fairer comparison, and there the gap is small.
- **The lists and the treebanks may share a source.** The tools the root lists come from may also
  have helped to make the treebank lemmas. I have not checked this. If they did, the numbers are
  flattered.
- **Names are left out.** The test skips proper nouns, because their lemmas keep the capital
  letter and the apostrophe (`Ankara'da`).
- **The treebanks disagree on derived words.** BOUN keeps `güçlü` ("strong") whole, while Penn
  often cuts it to `güç` ("strength").

## What I learned

1. **Test on text you did not write, and do it early.** My own set said 71%. The outside set said
   34%.
2. **Data beat clever rules.** A list of known roots did far more than thirteen grammar rules.
3. **Keep a change only if the numbers say so, on text that is not the test set.** And say so
   when the test set has been read.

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

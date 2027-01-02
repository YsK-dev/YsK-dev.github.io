---
title: "Rust ile Türkçe kök bulucu: %34'ten %83'e"
date: 2027-01-02
tags: ["turkish", "nlp", "search", "rust"]
type: post
---

Kök bulucu (İngilizcesi stemmer), bir kelimenin eklerini atar. Böylece `evler` ve `evde`
kelimelerinin ikisi de `ev` olur. Arama motorları bunu, bir sorgunun kelimenin bütün
biçimlerini bulması için kullanır. Rust dilinde Türkçe için bir kök bulucu yazıyorum. Adı
[Öz](https://github.com/oz-stemmer/oz).

İlk dış testte, ilk sürüm kelimelerin %34'ünde doğru kökü buldu. Hiçbir kural seçilirken
kullanılmamış yeni bir test setinde ise şimdi %83'ünde buluyor. Bu yazıda bunu nasıl ölçtüğümü, sayıyı neyin
yükselttiğini, neden ikinci bir test setine ihtiyaç duyduğumu ve testlerin hâlâ neyi
göstermediğini anlatıyorum.

## Türkçe neden zor

Türkçede ekler kelimeye art arda gelir. `kitaplardan`, `kitap` + `lar` + `dan` demektir. Kök
bulucu bu ekleri doğru sırayla çıkarmalıdır. Üç şey işi zorlaştırır:

- **Ekler ünlü uyumuna göre değişir:** `evler` ama `kitaplar`.
- **Kelimenin son harfi değişebilir.** `kitap`, `kitabı` olur. Kök bulucu `p` harfini geri
  koymalıdır.
- **Birçok kelimenin sonunda ek varmış gibi görünür, ama yoktur.** `trafik` tek başına bir
  kelimedir, `trafi` + `k` değildir.

## İlk gerçek test: %34

İşe kendi test setimle başladım: 218 satır, her satırda bir kelime ve doğru kökü. İlk sürüm
bunların %71'ini doğru buldu. Sonra kendi yazmadığım metinden bir test hazırladım.

Universal Dependencies projesi, her kelimenin sözlük biçimini (lemma) insanların tek tek
işaretlediği cümle koleksiyonları yayımlıyor. Bunlara treebank deniyor. Sekiz Türkçe
treebank'in test bölümünü aldım: gerçek cümlelerden 17.895 farklı kelime. Kök bulucunun verdiği
kök, bu sözlük biçimine eşitse doğru sayılıyor.

| Kök bulucu | Doğru kök |
|---|---|
| Kelimeyi hiç değiştirmemek | %22,6 |
| Snowball, yaygın kullanılan açık kaynaklı Türkçe kök bulucu | %50,7 |
| Öz, ilk sürüm | %33,9 |

Her kelime metinde geçtiği kadar sayılınca ilk sürüm, hiçbir şey yapmamaktan bile kötüydü:
%45,4. Her kelimeyi olduğu gibi bırakmak ise %49,6 veriyordu. İlk sürüm, kesilmemesi gereken
kelimeleri de kesiyordu: `çok` kelimesi `ço`, `iyi` kelimesi `i`, `trafik` de `trafi` oluyordu.

Kendi setim %71 diyordu. Dışarıdan alınan set %34 dedi. Kuralları kendi setime bakarak
yazmıştım. Bu yüzden kurallar o kelimelere uyuyor, başka kelimelere pek uymuyordu.

## Sayıyı ne yükseltti

Her satır, bir üstteki satırın üzerine bir değişiklik ekliyor. Sayılar bu eski test setinde,
aynı 17.895 kelimede, varsayılan modda ölçüldü. Bu set daha sonra değişiklikleri seçerken de
kullanıldı (bir sonraki bölüme bakın). Bu yüzden tablo son puanı değil, ilerlemeyi gösteriyor.

| Değişiklik | Eski sette doğru kök |
|---|---|
| İlk sürüm: yalnızca ek kuralları | %33,9 |
| Bilinen köklerden oluşan yerleşik bir liste | %76,0 |
| Kelimenin nereden bölünebileceğine dair dil bilgisi kuralları | %76,8 |
| Açık lisanslı kelime dosyalarından yapılmış bir kök listesi | %78,0 |
| Eksik ekler, düzensiz biçimler ve alıntı kelime işaretleri | %85,8 |
| Eğitim ve geliştirme dosyalarında seçilen ikinci tur düzeltmeler | %86,4 |

**İşin çoğunu bilinen kökler listesi yaptı.** Kurallar tek başına `trafik` kelimesinin bütün bir
kelime olduğunu bilemez. Yaklaşık 33.000 kökten oluşan bir listeyle Öz, ekleri yalnızca bildiği
bir kelimeye ulaşana kadar çıkarıyor ve orada duruyor. Böylece `trafik` ve `ankara` bütün
kalıyor. `şehre` kelimesi de düşen ünlüsü geri konarak `şehir` oluyor. Yalnızca bu değişiklik
sonucu %33,9'dan %76,0'a çıkardı.

**Dil bilgisi kuralları daha az işe yaradı.** Türkçede bir kelime her yerden bölünemez. Örneğin
"biz" anlamındaki kısa `-k` eki yalnızca geçmiş zaman ekinden ya da şart ekinden sonra gelir:
`geldik`, `gelsek`. Bu yüzden `trafik`, `trafi` + `k` olamaz. Bunun gibi on üç kural yazdım. Kök
listesi olmadan bu kurallar sonucu %33,9'dan %39,2'ye çıkardı. Listeyle birlikte ise yalnızca
0,8 puan eklediler, çünkü çoğu kelimenin cevabını liste zaten veriyor.

**Lisansı net bir kök listesi.** İlk liste Zemberek projesinden alınmıştı. Zemberek bu listeyi
Apache 2.0 lisansıyla yayımlıyor. Ana dosyasındaki kelimelerin yaklaşık %95'i Türk Dil Kurumu
sözlüğünde de var. Türkçenin bütün kelimelerini kapsamaya çalışan her liste bu sözlükle büyük
ölçüde örtüşür, yeni liste de öyle. Fark şu: yeni kaynakların yazarları lisansı doğrudan kelime
dosyalarına koymuş. Yeni liste iki araçtan geliyor: Google'ın turkish-morphology aracı (Apache
2.0) ve TRmorph (MIT). Buna Wikidata'dan (CC0) `türkiye` ve `bursa` gibi yaklaşık 650 tanınmış
ad ekledim. Yeni listede yaklaşık 82.500 kök var. Bunların çoğu kurallarla türetilmiş fiiller.
Kuralım şuydu: yeni liste en çok 1 puan kaybettirirse yine de ona geçecektim. Kaybettirmedi,
tersine kazandırdı: eski listeyle %76,8, yeni listeyle %78,0. Bu listeyle ilgili hiçbir seçim
treebank'lerin test bölümünde yapılmadı. Listenin oradaki puanına iki kez baktım: bir kez ilk
taslakta, bir kez de en sonda.

**Eksik ekler, birer birer.** Sonraki adımda ek tablosunun bilmediği biçimler eklendi: `olduğu`
ve `yapabilir` kelimelerindeki ekler gibi. 201 düzensiz biçimden oluşan bir tablo da eklendi:
`bana` kelimesi `ben`, `diyor` kelimesi `de` veriyor. Ayrıca son ünlüsü kalın olduğu hâlde ince
ünlülü ek alan 546 kök işaretlendi. Bunların çoğu alıntı kelime: `saat` kelimesi `saatta` değil
`saatte` olur. 23 ekleme önerilmişti. Her biri tek tek eklendi ve başka cümlelerde ölçüldü: BOUN
treebank'inin eğitim ve geliştirme bölümlerinde, 27.672 kelimede. Bir ekleme, yalnızca
bozduğundan açıkça daha çok kelimeyi düzeltirse kaldı. Değişen kelimeleri de tek tek okudum.
22'si kaldı. Çıkarılan tek ekleme BOUN'da 6 kelimeyi düzeltmiş, ama başka bir treebank'te 5
kelimeyi bozmuştu.

**İkinci tur, yalnızca eğitim ve geliştirme dosyalarında seçildi.** Bu tur, hâlâ kalan bazı hata gruplarını
düzeltti. `futbolcunun` kelimesi artık `futbolç` değil `futbolcu` veriyor, `içinde` kelimesi de
`iç` veriyor. Bu turdaki her kural, üç treebank'in eğitim ve geliştirme dosyalarında seçildi.
İki test seti de yalnızca en sonda puanlandı.

## Neden ikinci bir test setine ihtiyaç duydum

Bu noktada eski test seti artık yeni değildi. Yeni ekler başka cümlelerde ölçülmüştü, ama bu
ekler, bu setteki hataları sınıflandıran ve her birinin bu sette ne kazandıracağını tahmin eden
bir çalışmada önerilmişti. Bu yüzden ikinci bir test seti hazırladım ve onu kapalı tuttum:
UD_Turkish-ULU treebank'inin test dosyasından 5.800 farklı kelime. Öz üzerinde daha önce
yapılan hiçbir çalışma bu treebank'i kullanmamıştı. Hiçbir kural ya da kelime listesi bu set
göz önünde tutularak seçilmedi. Yanlış çıkan kelimelerine kimse bakmıyor. Set şimdiye kadar üç
kez puanlandı: bir kez hazırlandığında (%82,0), iki kez de ikinci turun sonunda, bir inceleme
düzeltmesinden önce ve sonra (iki seferde de %82,7). Bu puanlar yüzünden hiçbir şey
değiştirilmedi. Öne çıkan sayı artık bu setten geliyor. Eski set ise
yalnızca bir değişikliğin işleri bozup bozmadığını kontrol ediyor.

## Şu anki durum

Öz'ün iki modu var. Varsayılan mod, bildiği ilk kelimede duruyor. Agresif mod ise yeni kelime
yapan ekleri de çıkarıyor. Örneğin `-li` ekini atıyor, böylece `evli` kelimesi `ev` oluyor.

5.800 kelimelik yeni test setinde:

| Kök bulucu | Doğru kök (%95 güven aralığı) | Her kelime geçtiği kadar sayılınca |
|---|---|---|
| Kelimeyi hiç değiştirmemek | %20,2 (18,8 ile 21,7 arası) | %45,5 |
| Snowball | %45,9 (43,4 ile 48,5 arası) | %54,5 |
| **Öz** | **%82,7 (81,3 ile 84,0 arası)** | **%89,3** |
| Öz, agresif mod | %81,9 (80,5 ile 83,3 arası) | %89,0 |

- Öz, Snowball'dan 36,8 puan yukarıda (%95 güven aralığı 33,9 ile 39,5 arası).
- Bu sonuç, Öz'ün şu anda %86,4 aldığı eski setten daha düşük. Eski set Öz'ü olduğundan biraz daha
  iyi gösteriyor olabilir. Ama düşüşün bir kısmı farklı metinden ya da sözlük biçimlerinin farklı
  işaretlenmesinden de gelebilir. Yeni set, bunların her birinin ne kadar pay sahibi olduğunu
  söyleyemiyor.
- Eski sette en büyük fark fiillerde: Öz fiillerin %83,0'ında doğru kökü buluyor, Snowball
  %14,5'inde.
- %95 güven aralıkları, test kelimeleri 1.000 kez rastgele yeniden seçilerek hesaplandı. Bir
  kelimenin bütün biçimleri birlikte seçildi, çünkü bu biçimler çoğu zaman birlikte doğru ya da
  birlikte yanlış olur. Bu da aralıkları daha geniş ve daha gerçekçi yapıyor.

**Aramada fark çok daha küçük.** Öz'ü Rust ile yazılmış bir arama motoru olan Tantivy'ye
bağladım ve WebFAQ veri setinin Türkçe bölümünde denedim: Türk web sitelerinden 10.000 soru ve
144.846 cevap. Puan olarak nDCG@10 kullandım. Bu puan, doğru cevabın ilk 10 sonuç içinde ne
kadar yukarıda çıktığını gösteriyor. En iyi değer 1.

| Arama ayarı | nDCG@10 |
|---|---|
| Kök bulma yok | 0,475 |
| Snowball | 0,535 |
| Öz | 0,552 |
| Öz, agresif mod | 0,558 |

İki kök bulucu da aramayı belirgin şekilde iyileştiriyor. Öz, Snowball'un biraz önünde: agresif
modda fark +0,023 (%95 güven aralığı +0,018 ile +0,027 arası). Bu arama sayıları, son iki
değişiklik turundan önce ölçüldü. O sırada Öz, eski test setinde %78,0 alıyordu. Arama testi henüz
yeniden yapılmadı.

**Hız.** Komut satırı aracı, Apple M1 işlemcisinin tek çekirdeğinde, varsayılan modda saniyede
yaklaşık 494.000 kelime işliyor. Bir milyon kelimeyle beş kez ölçtüm, bu sayı ortadaki sonuç.
Bu ölçüm ikinci turdan önce yapıldı. İkinci tur işlemci süresini yaklaşık %1 artırıyor.

## Hâlâ yanlış olanlar

Aşağıdaki sayılar eski test setinden, çünkü yeni setin yanlış çıkan kelimelerine kimse bakmıyor.

- **İki anlamı olan kelimeler.** Öz bir kelimenin ne kadar sık kullanıldığını bilmiyor. Bu yüzden
  iki anlam arasında seçim yapamıyor. `sudan` kelimesini ülke adı Sudan olarak bırakıyor, `su` +
  `dan` olarak ayırmıyor. `verdi` kelimesi de bütün kalıyor, çünkü kök listesinde `verdi` diye
  az kullanılan bir isim de var. `yarıyor` kelimesi de hem `yaramak` ("işe yaramak") hem `yarmak`
  ("odun yarmak") fiilinden gelebilir. Öz `yar` kökünü seçiyor.
- **Gereğinden uzun kökler.** Kalan hataların en büyük grubu bu: 1.044 kelime. Bunların çoğu,
  listede ayrıca kelime olarak da geçen fiil biçimleri (`verdi`, `girdi`, `eder`) ve hâl eki
  almış kalıplaşmış sözler (`genelde`).
- **Dokunulmaması gereken kelimeler.** Zaten sözlük biçiminde olan 571 kelime hâlâ harf
  kaybediyor.
- **Zarflar.** Açık lisanslı liste zarflarda Zemberek listesinden daha kötü: açık liste %73,6,
  Zemberek listesi %79,7. Zemberek listesinde `günlerce` ve `usulca` gibi kalıplaşmış biçimler
  ayrı kelime olarak var. Açık kaynaklarda yok, bu yüzden Öz `günlerce` kelimesini `gün` olarak
  kesiyor.

## Testler neyi gösterir, neyi göstermez

Testler, kök bulucuları aynı gerçek metin üzerinde karşılaştırabiliyor. Bu metin dokuz ayrı
treebank'ten geliyor ve sözlük biçimleri işaretlenmiş. Ama testler her şeyi göstermiyor:

- **Yeni setin cümleleri yeni, ama kelimelerinin çoğu değil.** Kelimelerinin yaklaşık 4'te 3'ü,
  kuralların ayarlandığı metinlerde de geçiyor.
- **Yeni setteki sözlük biçimlerinin nasıl hazırlandığı belli değil.** Treebank'in kendi
  notlarında hem "otomatik dönüştürüldü" hem "elle işaretlendi" yazıyor. Aynı treebank'ten 100
  kelime elle kontrol edildi ve 3 yanlış sözlük biçimi bulundu. Eski sette bu sayı 6'ydı. Yani
  hiçbir kök bulucu %100'e ulaşamaz.
- **Eski set artık yeni değil.** Dil bilgisi kurallarının tutulup tutulmayacağına kısmen bu
  setteki puanlarına bakılarak karar verildi. Son adımdaki ekler de bu setin hatalarını inceleyen
  bir çalışmadan çıktı. Bu yüzden oradaki %86,4, Öz'ü olduğundan biraz daha iyi gösteriyor olabilir.
- **İki test de Öz'den yana.** İkisi de kelimenin sözlük biçimini istiyor. Snowball bunu vermeye
  çalışmıyor. Yalnızca aynı kökten gelen kelimelere aynı kökü vermeye çalışıyor, bu da arama için
  yeterli. Daha adil karşılaştırma arama testi. Orada fark küçük.
- **Listeler ve treebank'ler aynı kaynaktan beslenmiş olabilir.** Kök listelerini aldığım
  araçlar, treebank'lerdeki sözlük biçimleri hazırlanırken de kullanılmış olabilir. Bunu kontrol
  etmedim. Kullanıldıysa sayılar olduğundan iyi görünüyor.
- **Özel adlar testlerde yok.** Testler özel adları dışarıda bırakıyor, çünkü onların sözlük
  biçiminde büyük harf ve kesme işareti kalıyor (`Ankara'da`).
- **Treebank'ler türemiş kelimelerde anlaşamıyor.** BOUN `güçlü` kelimesini bütün bırakıyor, Penn
  ise çoğu zaman `güç` olarak kesiyor.

## Ne öğrendim

1. **Kendi yazmadığınız metinde test edin, hem de erkenden.** Kendi setim %71 diyordu. Dışarıdan
   alınan set %34 dedi.
2. **Veri, zekice kurallardan daha çok işe yaradı.** Bilinen kökler listesi, on üç dil bilgisi
   kuralından çok daha fazlasını yaptı.
3. **Bir değişikliği yalnızca sayılar destekliyorsa tutun.** Bunu da test setinde değil, başka
   bir metinde ölçün.
4. **Test seti eskir.** Hatalarını bir kez okuduysanız, öne çıkan sayıyı artık o setten
   alamazsınız. Yeni bir
   set hazırlayın, onu kapalı tutun ve her puanlamayı bir yere yazın.

## Deneyin

Öz henüz erken aşamada. PyPI, npm ya da crates.io'da paketi yok, bu yüzden kaynak koddan
derlemeniz gerekiyor:

```bash
git clone https://github.com/oz-stemmer/oz && cd oz
cargo build --release -p oz-cli
echo "kitaplardan" | target/release/oz   # kitap
```

Bir Python paketi, bir Node.js modülü, bir WebAssembly sürümü ve Tantivy için bir filtre de var.
Hepsi kaynak koddan derleniyor. Nasıl yapılacağını ve doğruluk testlerini kendiniz nasıl
çalıştıracağınızı [README](https://github.com/oz-stemmer/oz) dosyası anlatıyor.

Kök bulma, küçük harfe çevirmeden sonra gelir. Türkçede küçük harfe çevirmenin de kendi tuzağı
var. Onu [Aramayı bozan dört harf](/tr/post/2027-01-01-turkish-i-in-search/) yazısında anlattım.

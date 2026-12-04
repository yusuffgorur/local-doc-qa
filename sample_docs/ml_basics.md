# RAG (Retrieval-Augmented Generation) Temelleri

RAG, arama adımı ile metin üretimini birleştiren bir yapay zeka yaklaşımıdır.
Öncelikle belgeler örtüşen parçalara bölünür ve sayısal vektörlere dönüştürülür.
Kullanıcı bir soru sorduğunda, sorgu vektörleştirilir ve kayıtlı parçalarla kosinüs benzerliği üzerinden karşılaştırılır.
En yüksek skoru alan parçalar dil modeline bağlam olarak verilir; böylece yanıtlar doğrudan kaynak belgelere dayanır.

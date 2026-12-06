# CRF層を導入した非自己回帰型テキスト要約モデルの Viterbi デコーディングに繰り返し抑制を用いたクロスエントロピー最小化によるファインチューニングの報告。

## 計算を行った動機

我々は CRF 層を導入した非自己回帰型モデルにおいて繰り返し抑制のアルゴリズムを導入している。

https://qiita.com/toshiouchi/items/b7fcac13f0012ec4d3ad

一般的に CRF 層を導入したモデルでの学習においては、繰り返し抑制を考慮しない対数尤度の最大化が行われる。CRF 層を考慮した場合、シーケンス i - 1 から i　への遷移行列を導入する。遷移行列は次元の大きな2次元行列のために、計算資源の節約と計算時間を短くするために、放出確率に top-k 近似が必要になり、注目する語彙を少数に絞ることになる。繰り返し抑制を考慮しない対数尤度の最大化は、分母は近似の影響を受けるが、分子は近似の影響を受けない。この分子の近似の影響を受けないことが功を奏して、放出確率に top-k 近似

https://qiita.com/toshiouchi/items/cbf234d1040a90247fde

を行っても、繰り返し抑制を考慮しない対数尤度の最大化学習ではすべての語彙について学習を行うことができる。しかし、対数尤度最大化学習に繰り返し抑制を取り入れる方法がわからない。そのため、事前学習は繰り返し抑制のない対数尤度最大化で学習を行う。

https://qiita.com/toshiouchi/items/cbf234d1040a90247fde

繰り返し抑制を考慮した学習を行うためには、今回実施したようにファインチューニングとして、top-k 近似を用いた Viterbi デコーディングに繰り返し抑制を適用したクロスエントロピーロスによる学習を行うのが妥当と考えられる。

## 計算環境

### GPUについて

使用したGPUは、古いものになるが RTX A6000 Memory 48GB、1枚である。

### 学習データについて

学習データは、CNN Dailymail を使わせていただきました。文章のままのデータで学習を行うと、毎回、読み込みと tokenizer での token_id への変換に時間がかかる。このため、学習のために準備するデータは、 tokenizer で変換して pickle で保存したデータとした。データを作るプログラムを、build_data.ipynb として Github においておきます。Kaggle の CNN Dailymail のデータをダウンロードしておいてプログラムを動かしたと記憶しています。

## CRF層を導入した非自己回帰型テキスト要約モデルなど

### モデル

モデルは、

```
BERT + transformer_decoder + layer_norm + linear + CRF 層
```

である。BERT への入力は、CNN Dailymail の article を bert tokenizer を 512 token に制限して　tokenize したものである、教師データは、CNN Dailymail の highlights を 128 token に制限して tokenize したものである。BERT の出力シーケンス長は 512 であり、transformer_decoder への memory 入力のシーケンス長は 512 で、tgt 入力は 128 である。transformer_decoder は pytorch の transformer_decoder を用いた。transformer_decoder の出力シーケンス長は 128 であり（形状：(batch_size, 128, d_model = 1024 )）、これを、layer_norm と linear を通して、( batch_size, 128, len(tokenizer) ) に変換して、CRF層に入力する。CRF 層は、

https://arxiv.org/pdf/2102.08220

https://github.com/yxuansu/NAG-BERT/tree/main

の CRF 層( dynamic_crf_layer.py )を修正して用いた。尤度の分子を計算する _compute_score と分母を計算する _compute_normalizer は引用の Github そのものを使わせていただきました。forwrd は、Viterbi アルゴリズムに繰り返し抑制を反映できるように修正しました。CRF 層の Viterbi アルゴリズムの出力は、(batch_size, 128 ) です。

### テキスト長予測について

非自己回帰型テキスト要約では、生成する文章の長さを決めてやらないとモデルがうまく文章を生成できないようです。そこで、学習時には、テキスト長を教師文章の PAD を除外した部分の長さにし、その値を使って、テキスト長予測関数を学習させました。テキスト長予測関数は、

```
定義
 self.length_prediction_linear = nn.Linear( dim_embedding, max_target_length + 1  ).to(device)

関数の実行
predicted_text_logits = self.length_prediction_linear( memory[:,0,:] )
memory は、BERT の出力

損失関数
loss_length = criterion_length(predicted_text_logits, target_text_length)
target_text_length は、教師文章の長さ
```

のように、長さ自体を予測するのではなく、0から128 までの logits を予測して 学習させました。

### transformer_decoder の tgt 入力

モデルの説明において、transformer_decoder の memory 入力は BERT の出力ですが、tgt 入力が何だかわからないと思います。tgt 入力は、基本的に

```
[CLS],[MASK],[MASK]…[MASK],[SEP],[EOS],[EOS],[PAD]…[PAD]
-------------------テキスト長----------------
----------------------------128--------------------------
```
です。

### crf_beam_logits と教師文章のクロスエントロピーロス

#### crf_loss

CRF層の学習を行うために crf_loss を計算した。crf_loss は、crf_beam_logits と教師文章の top-k 近似を意識したクロスエントロピーロスであり、

```
mask = (beam_targets == labels.unsqueeze(-1))  # 形状: (B, S, beam)

is_in_beam = mask.any(dim=-1)  # 形状: (B, S)

captions_beam = torch.argmax(mask.to(torch.int32), dim=-1)  # 形状: (B, S)

PAD_TOKEN_ID = 0
is_not_pad = (labels != PAD_TOKEN_ID)  # 形状: (B, S)

valid_mask = is_in_beam & is_not_pad

IGNORE_IDX = -100
captions_beam = torch.where(valid_mask, captions_beam, torch.tensor(IGNORE_IDX, device=labels.device))

criterion2 = nn.CrossEntropyLoss(ignore_index=IGNORE_IDX)
crf_loss = criterion2(crf_beam_logits.transpose(1, 2), captions_beam)                        

```
で求める。ここで、beam_targets は、emissions を CRF層 へ渡す放出確率を top-k 近似したときに次のように定義されるものです。beam を beam幅として、

```
beam_emssions_score, beam_targets = torch.topk( emissions, beam, -1 )
```

です。labels は教師文章です。

#### crf_beam_logits

crf_beam_logits は、beam_emission_scores と beam_transition_matrix を、top-k 近似された放出確率と転移確率として、

```
def compute_crf_beam_logits(self, beam_emission_scores, beam_transition_matrix ):

    batch_size, seq_len = beam_emission_scores.size()[:2]
    B = batch_size
    device = beam_emission_scores.device
    
    traj_tokens = []
    step_logits = []
    finalized_tokens = []
    
    # compute the normalizer in the log-space
    score = beam_emission_scores[:, 0]  # B x K
    dummy = torch.arange(beam, device=score.device).expand(*score.size()).contiguous()
    step_logits_t0 = score
    
    beam_history = beam_targets[:, 0].unsqueeze(-1) # [B, beam, 1]

    for i in range(1, seq_len):
        # _score_matrix 形状: [B, beam_from, beam_to]
        _score_matrix = score.unsqueeze(-1) + beam_transition_matrix[:, i-1, :, :]
        _score_matrix = _score_matrix + beam_emission_scores[:, i].unsqueeze(1)

        step_logitss.append(_search_matrix)

        # _score: [B, beam_to], _index: [B, beam_to] 
        _score, _index = _search_score_matrix.max(dim=1)

        if masks is not None:
            score = torch.where(masks[:, i: i+1], _score, score)
            index = torch.where(masks[:, i: i+1], _index, dummy)
        else:
            score, index = _score, _index

        traj_tokens.append(index)


    _, _index = torch.max(score, dim=1)
    current_sampled_index = _index
    finalized_tokens.append(current_sampled_index.unsqueeze(-1))

    for idx in reversed(traj_tokens):
        previous_index = finalized_tokens[-1]
        finalized_tokens.append(idx.gather(1, previous_index))

    finalized_tokens.reverse()
    finalized_tokens = torch.cat(finalized_tokens, 1)
    finalized_tokens = beam_targets.gather(2, finalized_tokens[:, :, None])[:, :, 0]


    mask = beam_targets == finalized_tokens.unsqueeze(-1) #B,S,W
    sampled_beam_idx2 = torch.argmax(mask.to(torch.int32), dim=-1)

    beam_logits = []
    for i3, logits_step in enumerate( reversed( step_logits )):
        i4 = seq_len - i3 - 1
        previous_beam_index = sampled_beam_idx2[:,i4-1]
        prob_from_prev = logits_step.gather(1, previous_beam_index[:, None, None].expand(-1, 1,  beam))
        beam_logits.append( prob_from_prev.squeeze(1) )

    beam_logits.append( step_logits_t0 )
    beam_logits = torch.stack( beam_logits, dim = 0 )
    beam_logits = torch.flip( beam_logits, dims = (0, ) )
    beam_logits = beam_logits.permute( 1, 0, 2 )
    crf_beam_logits = beam_logits            

    return crf_beam_logits
```
で計算されます。

## 計算について

### 損失のグラフ

損失は

```
loss = 1.0 * crf_loss + ce_coef * ce_loss + length_coef * length_loss
```

とした。ここで、ce_loss は、transformer_decoder の出力を layer_norm と linear に通した放出確率と教師文章のクロスエントロピーロスです。

#### 全体のグラフ

![Screenshot from 2026-12-04 11-23-22.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/c6a0f91b-326b-43e5-aa47-6efca3ab9829.png)

#### crf_loss
![Screenshot from 2026-12-04 11-23-58.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/ae7f51be-319b-44c7-81e9-a7b2f61f6de1.png)

#### ce_loss
![Screenshot from 2026-12-04 11-24-26.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/fd179810-88d0-487b-97d1-f906038176d7.png)

#### length_loss
![Screenshot from 2026-12-04 11-24-45.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/c5d433b4-2af1-4245-87b2-aad414bb7278.png)

### 各指標のグラフ

#### rouge1
![Screenshot from 2026-12-04 11-25-13.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/b60d2fa2-fa78-45fd-8475-a60857bccdfc.png)


#### rouge2
![Screenshot from 2026-12-04 11-25-33.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/dd265085-9343-4a3b-8910-a29bc1524d11.png)

#### rougeL

![Screenshot from 2026-12-04 11-25-55.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/839ec0e3-1e7b-4334-be1f-0b38e799b7b1.png)


#### bert

![Screenshot from 2026-12-04 11-26-12.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/477d078a-99c5-494d-b87a-d7e981ae1b3c.png)

#### bleu

![Screenshot from 2026-12-04 11-26-33.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/bc27b999-3de8-4a32-8ba9-d737c98dba18.png)


#### wer

![Screenshot from 2026-12-04 11-26-53.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/1b3aa710-18fd-4da6-8ebd-3dcc5a14dd29.png)

#### return

![Screenshot from 2026-12-04 11-27-15.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/56859356-fa41-42a7-a9f1-7995b1dfaae9.png)


```
return = 5.0 * rouge1 + 5.0 * rouge2 + 5.0 * rougeL + 1.0 * bert
```

## テストデータでのテスト

テストデータは1000データで batch_size = 24です。テストプログラムは 10 イタレーション計算を行い、その平均（mean) と標準偏差（std)　です。

### ファインチューニング前のデータ( repeat_penalty = 0.0 )

```
              mean       std
rouge1    : 0.2943       0.0
rouge2    : 0.1037       7.0245e-9
rougeL    : 0.2431       7.0245e-9
bert      : 0.7899       6.8826e-8
bleu      : 0.1365       0.0
wer       : 0.7082       5.2566e-8
length    : 0.0426       3.9268e-9
rc hypo   :27.4090       0.0
rc label  : 4.8580       5.0263e-7
```

ここで、length は推論した文章の長さと教師文章の長さの差を 128 トークンで割った絶対値の平均です。rc hypo は推論した文章の repeat countであり、rc label は教師文章のrepeat count です。


### ファインチューニング後のデータ( repeat_penalty = 0.0870 

```
              mean       std
rouge1    : 0.3923       3.2948e-8
rouge2    : 0.1173       6.0834e-9
rougeL    : 0.2763       1.7206e-8
bert      : 0.8117       1.1585e-7
bleu      : 0.1468       1.9237e-8
wer       : 0.6767       9.3190e-8
length    : 0.0419       0.0
rc hypo   : 6.4140       5.0263e-7
rc label  : 4.8580       5.0263e-7
```

### ファインチューニング前のデータ( repeat_penalty = 0.0870 )

```
              mean       std
rouge1    : 0.3793       3.1414e-8
rouge2    : 0.1133       8.9545e-9
rougeL    : 0.2695       1.7206e-8
bert      : 0.8116       5.9605e-8
bleu      : 0.1454       1.2167e-8
wer       : 0.6919       6.2829e-8
length    : 0.0426       3.9268e-9
rc hypo   : 2.0780       2.5132e-7
rc label  : 4.8580       5.0263e-7
```

## まとめ

ファインチューニングができていることが分かる。

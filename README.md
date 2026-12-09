# A report on fine-tuning a non-autoregressive text summarization model—incorporating a CRF layer—via cross-entropy minimization, utilizing repetition suppression during Viterbi decoding.

## Motivation for performing the calculations

We incorporate a repetition-suppression algorithm into a non-autoregressive model that employs a CRF layer.

https://github.com/toshiouchi/stochastic_viterbi_sampling

In models incorporating a CRF layer, training is generally performed by maximizing the log-likelihood without accounting for repetition suppression. When a CRF layer is used, a transition matrix representing transitions from sequence position $i-1$ to $i$ is introduced. Because this transition matrix is ​​high-dimensional, top-$k$ and low-rank approximations are employed to conserve computational resources and reduce computation time; specifically, the top-$k$ approximation restricts the vocabulary under consideration to a smaller subset. When maximizing the likelihood without repetition suppression, the numerator of the likelihood is affected by the low-rank approximation but remains unaffected by the top-$k$ approximation, allowing the model to be trained over the entire vocabulary. Conversely, in training based on cross-entropy loss—where repetition suppression is applied during Viterbi decoding—the scope of training is limited to the vocabulary selected via the top-$k$ approximation; consequently, this approach is unsuitable for the initial stages of training. Therefore, pre-training is conducted by maximizing the log-likelihood without repetition suppression.

https://github.com/toshiouchi/text_summarize_glat

To incorporate repetition suppression into the training process, an appropriate approach—as employed here—is to perform fine-tuning using a cross-entropy loss, where repetition suppression is applied to Viterbi decoding with top-k approximation.

## Computing environment

### About GPU

The GPU used—though an older model—is a single RTX A6000 with 48GB of memory.

### About training data

For the training data, I used the CNN/DailyMail dataset. If the data is used in its raw text format, the processes of loading it and converting it into token IDs via a tokenizer become time-consuming each time. To address this, I prepared the training data by first processing it through the tokenizer and then saving the result as a pickle file. You can find the script used to generate this data—`build_data.ipynb`—on GitHub. If I recall correctly, I ran this script after downloading the CNN/DailyMail dataset from Kaggle.

## Non-autoregressive text summarization models incorporating a CRF layer, etc.

### model

The model architecture is as follows:

```
BERT + transformer_decoder + layer_norm + linear + CRF layer
```

The input to the BERT model consists of articles from the CNN/DailyMail dataset, tokenized using the BERT tokenizer and truncated to 512 tokens. The training targets (ground truth) consist of the corresponding highlights from the CNN/DailyMail dataset, tokenized and truncated to 128 tokens. The output sequence length from the BERT model is 512; this serves as the "memory" input to the `transformer_decoder`, while the target (`tgt`) input has a sequence length of 128. We utilized the `transformer_decoder` implementation from PyTorch. The output of the `transformer_decoder` has a sequence length of 128 (with a shape of `(batch_size, 128, d_model=1024)`). This output is passed through a layer normalization (`layer_norm`) and a linear layer to produce a tensor of shape `(batch_size, 128, len(tokenizer))`, which is then fed into the CRF layer.

For the CRF layer, we used a modified version of the implementation (`dynamic_crf_layer.py`) found in the following resources:

https://arxiv.org/pdf/2102.08220

https://github.com/yxuansu/NAG-BERT/tree/main

We incorporated the original `_compute_score` (for calculating the numerator of the likelihood) and `_compute_normalizer` (for the denominator) functions directly from the referenced GitHub repository. The `forward` method was modified to allow the Viterbi algorithm to account for repetition suppression. The output of the Viterbi algorithm within the CRF layer has a shape of `(batch_size, 128)`.

### On Text Length Prediction

n non-autoregressive text summarization, the model often struggles to generate coherent text unless the target length is specified. To address this, during training, we set the target length to the length of the ground-truth text (excluding padding tokens) and used this value to train a text-length prediction function. The text-length prediction function is implemented as follows:

```
Definition
self.length_prediction_linear = nn.Linear(dim_embedding, max_target_length + 1).to(device)

Execution
predicted_text_logits = self.length_prediction_linear(memory[:, 0, :])
(where 'memory' is the output from BERT)

Loss Function
loss_length = criterion_length(predicted_text_logits, target_text_length)
(where 'target_text_length' is the length of the ground-truth text)
```

Rather than predicting the length value directly, the model is trained to predict logits corresponding to a range of lengths (from 0 to 128).

### `tgt` input for `transformer_decoder`

In the model description, the `memory` input for the `transformer_decoder` is the output from BERT; however, it may not be clear what the `tgt` input is. Essentially, the `tgt` input looks like this:

```
[CLS],[MASK],[MASK]…[MASK],[SEP],[EOS],[EOS],[PAD]…[PAD]
-------------------Text Length----------------
----------------------------128--------------------------
```

### Cross-entropy loss between `crf_beam_logits` and the ground-truth text

#### crf_loss

To train the CRF layer, we calculate `crf_loss`. This loss is a cross-entropy loss based on `crf_beam_logits` and a top-k approximation of the target sequences, computed as follows:

```
mask = (beam_targets == labels.unsqueeze(-1))  # Shape: (B, S, beam)

is_in_beam = mask.any(dim=-1)  # Shape: (B, S)

captions_beam = torch.argmax(mask.to(torch.int32), dim=-1)  # Shape: (B, S)

PAD_TOKEN_ID = 0
is_not_pad = (labels != PAD_TOKEN_ID)  # Shape: (B, S)

valid_mask = is_in_beam & is_not_pad

IGNORE_IDX = -100
captions_beam = torch.where(valid_mask, captions_beam, torch.tensor(IGNORE_IDX, device=labels.device))

criterion2 = nn.CrossEntropyLoss(ignore_index=IGNORE_IDX)
crf_loss = criterion2(crf_beam_logits.transpose(1, 2), captions_beam)                        

```

Here, `beam_targets` is defined as follows, based on a top-k approximation of the emission probabilities passed from `emissions` to the CRF layer. Letting `beam` represent the beam width:

```
beam_emissions_score, beam_targets = torch.topk( emissions, beam, -1 )
```

`labels` refers to the ground-truth sequences.

#### crf_beam_logits

`crf_beam_logits` is calculated using `beam_emission_scores` and `beam_transition_matrix`—representing top-k approximated emission and transition probabilities—as follows:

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

## About calculation

### Loss graph

The loss is defined as follows:

```
loss = 1.0 * crf_loss + ce_coef * ce_loss + length_coef * length_loss
```

Here, `ce_loss` is the cross-entropy loss between the ground-truth text and the emission probabilities—obtained by passing the output of the `transformer_decoder` through a `layer_norm` layer and a linear layer.

#### Loss graph

![Screenshot from 2026-12-04 11-23-22.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/c6a0f91b-326b-43e5-aa47-6efca3ab9829.png)

#### crf_loss
![Screenshot from 2026-12-04 11-23-58.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/ae7f51be-319b-44c7-81e9-a7b2f61f6de1.png)

#### ce_loss
![Screenshot from 2026-12-04 11-24-26.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/fd179810-88d0-487b-97d1-f906038176d7.png)

#### length_loss
![Screenshot from 2026-12-04 11-24-45.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/c5d433b4-2af1-4245-87b2-aad414bb7278.png)

### Graphs for each indicator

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

## Testing with test data

The test data consists of 1,000 samples, with a `batch_size` of 24. The test program performs 10 iterations, and the results shown are the mean and standard deviation.

### Data before fine-tuning ( repeat_penalty = 0.0 )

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

Here, `length` is the average of the absolute differences between the lengths of the inferred text and the reference (ground-truth) text, divided by 128 tokens. `rc_hypo` represents the repeat count of the inferred text, while `rc_label` represents the repeat count of the reference text.


### Data after fine-tuning (repeat_penalty = 0.0870 )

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

### Data before fine-tuning ( repeat_penalty = 0.0870 )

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

## Summary

It is evident that fine-tuning has been performed.

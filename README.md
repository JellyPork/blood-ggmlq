# ggmlq

`ggmlq` reads, writes and multiplies the quantized tensors in GGUF model files. It's written in
[Blood](https://github.com/anomalyco/blood) and only needs `std`.

Blood's own `gguf` package finds the tensors in a model file but leaves their data as bytes. Use
`ggmlq` to turn those bytes into `f32` values, or to multiply them by a vector as they are. The
results have the same bits as ggml's.

> [!WARNING]
> This package is experimental. Blood is pre-alpha and its ownership checker has known gaps. I test
> against ggml, but nobody has audited the code. Only Blood 0.0.26 is
> [supported](COMPATIBILITY.md).

The library asks for no capabilities and has no FFI or `unsafe` code. If a length is wrong, an input
is NaN or infinite, or a scale doesn't fit the format, you get a typed error.

## Install

```sh
blood pkg add github:JellyPork/blood-ggmlq@v0.1.1 --path ggmlq
blood pkg lock
```

## Use

Decode a tensor that the `gguf` package found:

```blood
/// The values of tensor `name` in the GGUF file `file`.
fn weights(file: [u8], name: str) -> Option<Vec<f32>> {
    let info = gguf.inspect(file, file.len())
    let t = gguf.find_tensor(file, info, name)?
    let bytes = gguf.tensor_data_span(info, t)?.slice(file)?
    let format = ggmlq.Format.from_ggml_type(t.elem_type)?
    (try ggmlq.decode(format, bytes)).ok()
}
```

Quantize values, and multiply the rows by a vector without decoding them:

```blood
test "multiply two quantized rows by a vector" {
    let rows = ggmlq.encode(.Q8_0, Vec.filled(64, 0.5f32))?
    let x = ggmlq.Activations.new(.Q8_0, Vec.filled(32, 2.0f32))?
    let y: [f32; 2] = [0.0; 2]
    x.matvec(rows, mut y)?
    assert (y[0] - 32.0).abs() < 0.1
}
```

`decode_into` and `encode_into` work on slices and don't allocate. To read one row of a matrix, pass
that row's bytes. `blood map 'ggmlq.*' --docs` lists the whole API.

### Example program

[`cli/`](cli/main.blood) lists the tensors of a model with their range, and decodes one to raw `f32`:

```sh
blood build ggmlq_cli.main -o ./ggmlq-cli
./ggmlq-cli list model.gguf
./ggmlq-cli decode model.gguf blk.0.attn_k.weight out.f32
```

## Formats

| Format | Decode | Encode | Multiply |
|---|---|---|---|
| F32, F16, BF16 | yes | yes | no |
| Q8_0, Q4_0 | yes | yes | yes |
| Q4_1, Q5_0, Q5_1 | yes | yes | no |
| Q4_K | yes | no | yes |
| Q2_K, Q3_K, Q5_K, Q6_K | yes | no | no |
| TQ1_0, TQ2_0 | yes | no | no |

`Format.from_ggml_type` returns `.None` for types it doesn't know, such as IQ and MXFP4. A name like
Q4_K_M describes a whole file, which mixes several of the formats above.

Products run on one thread. To use more, split the rows between them.

## Testing

`blood test` works offline. It compares the output for generated blocks with hashes that come from
ggml's C code, which you can [regenerate](oracle/README.md). It also checks round trips, error cases,
all 65,536 `f16` values and random bytes.

I also decoded four real GGUF files with ggml and `ggmlq`. All 1,056 tensors I compared were
[identical](oracle/README.md#real-models).

Products match ggml's AVX2 kernels. Its kernels for other CPUs add in a different order, so their last
bits can differ.

## Speed

Products are slower than ggml's. On my laptop they take 2.1 to 3.7 times as long, or 1.4 to 1.8 times
if you build with `BLOOD_CPU=native`. Decoding takes 0.25 to 1.30 times as long, depending on the
format. The [benchmark page](bench/README.md) has every number and how I measured it.

## More

See the [changelog](CHANGELOG.md), and [how to contribute](CONTRIBUTING.md) or
[release](RELEASING.md). The code has an [MIT license](LICENSE) and follows ggml's, which has
[its own notice](THIRD_PARTY_NOTICES.md). Neither Anomaly nor the ggml authors are involved in this
project.

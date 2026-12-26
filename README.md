# ggmlq

Reads, writes and multiplies the quantized tensor formats of ggml and GGUF files, in pure
[Blood](https://github.com/anomalyco/blood).

Blood's own `gguf` package finds the tensors in a model file, but leaves their data as bytes.
`ggmlq` turns those bytes into numbers.

> [!WARNING]
> **Experimental.** Blood is pre-alpha, and its ownership checker has known gaps. This package is
> tested against ggml but not audited. It works with Blood 0.0.23 only; see [Compatibility](COMPATIBILITY.md).

- **Exact.** Decoding, encoding and products give the same bits as ggml. See [Testing](#testing).
- **Contained.** No capabilities, no FFI, no `unsafe`, and no dependencies outside `std`.
- **Strict.** Wrong lengths, NaNs and scales that don't fit are typed errors, not bad output.

## Install

```sh
blood pkg add github:OWNER/blood-ggmlq@v0.1.0 --path ggmlq
blood pkg lock
```

`OWNER` stands for the account that hosts this repository, which isn't published yet.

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

The IQ, MXFP4 and other newer types aren't supported: `Format.from_ggml_type` answers `.None` for
them. Names such as Q4_K_M describe a whole file, which mixes several of these formats.

Products run on one thread. Split the rows yourself to use more.

## Testing

`blood test` runs everything, offline. What each part shows:

- **Same bits as ggml:** hashes from ggml's own C code, for 64 generated blocks in each quantized
  format, F16 and BF16. The [oracle](oracle/README.md) regenerates them.
- **Real models:** `oracle/compare.c` decodes whole GGUF files with both. All 1,056 tensors compared
  in four files were identical ([details](oracle/README.md#real-models)).
- **Properties:** round trips stay within one step of the format, and products stay close to those
  of the decoded rows.
- **Limits:** every refusal, all 65,536 `f16` values, and random bytes in every format.

These are tests, not proofs.

ggml's kernels for other CPUs add in another order, so there its own products can differ from these
in the last bits.

## Speed

On one laptop, decoding takes 0.25 to 1.24 times as long as ggml, and products take 2.2 to 3.5 times
as long, or 1.4 to 1.8 times with `BLOOD_CPU=native`. See the [numbers, method and
caveats](bench/README.md).

## More

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Releasing](RELEASING.md) ·
[MIT license](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md)

This project isn't affiliated with Anomaly or the ggml authors.

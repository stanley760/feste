use feste::BPETokenizer;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tokenizer = BPETokenizer::load("tokenizer_runs/run_1796092032/tokenizer_1024.json")?;

    // "提问"：把问题转成 token ID（这就是将来喂给模型的输入）
    let question = "SolidGoldMagikarp";
    let ids: Vec<usize> = tokenizer.encode(question);
    println!("Token IDs: {:?}", ids);
    println!("Token 数量: {}", ids.len());

    // "回答"（模型输出的部分）：把模型生成的 ID 序列转回文本
    let text: String = tokenizer.decode(&ids);
    println!("解码结果: {}", text);

    Ok(())
}

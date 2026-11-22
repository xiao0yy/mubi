//! Convert the licensed upstream ARPA statistics without retraining or test answers.
use mubi::word_lm::WordModel;
use std::{fs::File, io::BufReader, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: compile-word-model source.arpa output.bin".into());
    }
    let model = WordModel::from_arpa(BufReader::new(File::open(&args[0])?))?;
    model.write(Path::new(&args[1]))?;
    println!(
        "compiled {} corpus vocabulary entries",
        model.vocabulary_size()
    );
    Ok(())
}

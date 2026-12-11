//! The ring and the batch types used the way the engine uses them: two OS threads, one ring in
//! each direction, batches recycled instead of allocated.

use engine_proto::{ExecutionBatch, ExecutionResult, spsc};
use std::thread;

/// Retries `step` until it yields a value, giving the other thread the core in between.
fn until<T>(mut step: impl FnMut() -> Option<T>) -> T {
    loop {
        if let Some(value) = step() {
            return value;
        }
        thread::yield_now();
    }
}

/// Pushes `value`, waiting while the ring is full. The value is moved, never cloned.
fn send<T>(tx: &mut spsc::Producer<T>, mut value: T) {
    loop {
        match tx.push(value) {
            Ok(()) => return,
            Err(back) => {
                value = back;
                thread::yield_now();
            }
        }
    }
}

#[test]
fn two_million_values_arrive_once_and_in_order() {
    const COUNT: u64 = 2_000_000;
    // A small ring, so that it is full or empty most of the time and both edge paths run.
    let (mut tx, mut rx) = spsc::channel::<u64>(64).unwrap();
    let producer = thread::spawn(move || {
        for v in 0..COUNT {
            send(&mut tx, v);
        }
    });
    for expected in 0..COUNT {
        let got = until(|| rx.pop());
        assert_eq!(
            got, expected,
            "values must arrive in the order they were pushed"
        );
    }
    producer.join().unwrap();
    assert_eq!(rx.pop(), None);
    assert!(rx.is_closed());
}

#[test]
fn owned_values_cross_threads_without_being_copied_or_lost() {
    const COUNT: usize = 50_000;
    let (mut tx, mut rx) = spsc::channel::<Box<[usize; 4]>>(8).unwrap();
    let producer = thread::spawn(move || {
        for v in 0..COUNT {
            send(&mut tx, Box::new([v; 4]));
        }
    });
    let mut sum = 0usize;
    for v in 0..COUNT {
        let boxed = until(|| rx.pop());
        assert_eq!(*boxed, [v; 4]);
        sum += boxed[0];
    }
    producer.join().unwrap();
    assert_eq!(sum, COUNT * (COUNT - 1) / 2);
}

/// What `CLAUDE.md` §1 pillar 1 describes: the control thread fills a batch and sends it, the
/// execution thread answers and sends it back, and after start-up nobody allocates a batch or a
/// result again. A batch and the result that will answer it travel together, so the same heap
/// buffers must keep coming round.
#[test]
fn batches_are_recycled_between_control_and_execution() {
    const POOL: usize = 4;
    const ROUNDS: u64 = 20_000;
    const B: u32 = 16;
    type Message = (ExecutionBatch, ExecutionResult);

    let (mut to_exec, mut from_control) = spsc::channel::<Message>(POOL).unwrap();
    let (mut to_control, mut from_exec) = spsc::channel::<Message>(POOL).unwrap();

    let execution = thread::spawn(move || {
        for _ in 0..ROUNDS {
            let (batch, mut result) = until(|| from_control.pop());
            batch
                .validate(B)
                .expect("the control plane sent a valid batch");
            result.clear();
            result.batch_id = batch.batch_id;
            let first_decode_row = batch.num_rows() - batch.num_decode_seqs as usize;
            for (i, row) in batch.rows().filter(|row| row.decode).enumerate() {
                // "Sample" something the control side can check.
                let token = batch.token_ids[row.tokens.start] + row.context_len;
                result
                    .sampled_tokens
                    .push(((first_decode_row + i) as u64, token));
            }
            send(&mut to_control, (batch, result));
        }
    });

    let mut pool: Vec<Message> = (0..POOL)
        .map(|_| {
            (
                ExecutionBatch::with_capacity(64, 8, 32),
                ExecutionResult::with_capacity(8),
            )
        })
        .collect();
    let mut batch_buffers: Vec<*const u32> = pool.iter().map(|m| m.0.token_ids.as_ptr()).collect();
    let mut result_buffers: Vec<*const (u64, u32)> =
        pool.iter().map(|m| m.1.sampled_tokens.as_ptr()).collect();
    batch_buffers.sort();
    result_buffers.sort();

    let mut sent = 0u64;
    let mut received = 0u64;
    while received < ROUNDS {
        while sent < ROUNDS {
            let Some((mut batch, result)) = pool.pop() else {
                break;
            };
            batch.clear();
            batch.batch_id = sent;
            let position = (sent % 40) as u32;
            let table = [3, 9, 4];
            let slot = table[(position / B) as usize] * B + position % B;
            batch
                .push_row(0, &[1, 2, 3], &[5 * B, 5 * B + 1, 5 * B + 2], &[5], false)
                .unwrap();
            batch
                .push_row(position, &[sent as u32], &[slot], &table, true)
                .unwrap();
            match to_exec.push((batch, result)) {
                Ok(()) => sent += 1,
                Err(message) => {
                    pool.push(message);
                    break;
                }
            }
        }
        if let Some((batch, result)) = from_exec.pop() {
            assert_eq!(
                batch.batch_id, received,
                "results come back in submission order"
            );
            result.validate_for(&batch).unwrap();
            let position = (received % 40) as u32;
            assert_eq!(result.sampled_tokens, [(1, received as u32 + position + 1)]);
            assert!(
                batch_buffers
                    .binary_search(&batch.token_ids.as_ptr())
                    .is_ok()
                    && result_buffers
                        .binary_search(&result.sampled_tokens.as_ptr())
                        .is_ok(),
                "a message came back with a buffer that was not in the start-up pool"
            );
            pool.push((batch, result));
            received += 1;
        } else {
            thread::yield_now();
        }
    }
    execution.join().unwrap();
    assert_eq!(pool.len(), POOL, "every batch is back in the pool");
}

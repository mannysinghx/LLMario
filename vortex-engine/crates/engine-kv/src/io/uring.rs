//! The `io_uring` engine (Linux): requests go to the kernel through a submission ring and
//! complete through a completion ring, with no worker threads.

use super::{IoCompletion, IoEngine, IoRequest};
use io_uring::{IoUring, opcode, types};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::sync::Arc;

/// How often a request the kernel asked to be retried (`EINTR`, `EAGAIN`) is submitted again
/// before the error is reported.
const MAX_RETRIES: u8 = 8;

struct Pending {
    req: IoRequest,
    retries: u8,
}

pub struct UringEngine {
    ring: IoUring,
    /// Keeps the descriptor the ring's requests name open.
    file: Arc<File>,
    /// In-flight requests, indexed by request id.
    pending: Box<[Option<Pending>]>,
    in_flight: usize,
}

impl UringEngine {
    pub fn new(file: Arc<File>, depth: u32) -> std::io::Result<Self> {
        let ring = IoUring::new(depth)?;
        Ok(UringEngine {
            ring,
            file,
            pending: (0..depth).map(|_| None).collect(),
            in_flight: 0,
        })
    }

    /// Queues `req` and tells the kernel about it.
    fn enqueue(&mut self, req: &IoRequest) -> std::io::Result<()> {
        let len = u32::try_from(req.len)
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        let fd = types::Fd(self.file.as_raw_fd());
        let entry = if req.write {
            opcode::Write::new(fd, req.buf.cast_const(), len)
                .offset(req.offset)
                .build()
        } else {
            opcode::Read::new(fd, req.buf, len)
                .offset(req.offset)
                .build()
        }
        .user_data(u64::from(req.id));
        // SAFETY: the entry names a descriptor this engine keeps open and a buffer that, by the
        // contract of `IoEngine::submit`, stays valid and untouched until the request completes.
        unsafe { self.ring.submission().push(&entry) }
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::WouldBlock))?;
        self.ring.submit()?;
        Ok(())
    }
}

impl IoEngine for UringEngine {
    fn name(&self) -> &'static str {
        "io_uring"
    }

    fn capacity(&self) -> usize {
        self.pending.len()
    }

    fn in_flight(&self) -> usize {
        self.in_flight
    }

    unsafe fn submit(&mut self, req: IoRequest) -> std::io::Result<()> {
        if self.in_flight == self.pending.len() {
            return Err(std::io::ErrorKind::WouldBlock.into());
        }
        match self.pending.get(req.id as usize) {
            Some(None) => {}
            _ => return Err(std::io::ErrorKind::InvalidInput.into()),
        }
        self.enqueue(&req)?;
        self.pending[req.id as usize] = Some(Pending { req, retries: 0 });
        self.in_flight += 1;
        Ok(())
    }

    fn reap(&mut self, wait: bool, out: &mut Vec<IoCompletion>) -> std::io::Result<()> {
        if wait && self.in_flight > 0 {
            self.ring.submit_and_wait(1)?;
        }
        loop {
            let Some(cqe) = self.ring.completion().next() else {
                break;
            };
            let id = cqe.user_data() as u32;
            let Some(pending) = self.pending.get_mut(id as usize).and_then(Option::as_mut) else {
                continue; // not a request of ours; nothing to report it against
            };
            let code = cqe.result();
            let result = if code < 0 {
                let errno = -code;
                if (errno == libc::EINTR || errno == libc::EAGAIN) && pending.retries < MAX_RETRIES
                {
                    pending.retries += 1;
                    let req = pending.req;
                    match self.enqueue(&req) {
                        Ok(()) => continue,
                        Err(e) => Err(e),
                    }
                } else {
                    Err(std::io::Error::from_raw_os_error(errno))
                }
            } else if code as usize != pending.req.len {
                // A block is read or written whole. A short transfer means the file is not the
                // size the cache made it, or the device is full.
                Err(if pending.req.write {
                    std::io::ErrorKind::WriteZero.into()
                } else {
                    std::io::ErrorKind::UnexpectedEof.into()
                })
            } else {
                Ok(())
            };
            self.pending[id as usize] = None;
            self.in_flight -= 1;
            out.push(IoCompletion { id, result });
        }
        Ok(())
    }
}

impl Drop for UringEngine {
    fn drop(&mut self) {
        // The kernel may still be reading or writing the callers' buffers. Wait for every
        // request before letting go, so that nothing touches a buffer after the engine is gone.
        let mut sink = Vec::with_capacity(self.pending.len());
        while self.in_flight > 0 {
            sink.clear();
            if self.reap(true, &mut sink).is_err() {
                break;
            }
        }
    }
}

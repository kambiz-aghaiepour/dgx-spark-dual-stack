# Archive disks — 2 TB USB SSDs, one per Spark

The serving weights live in `/srv/mia/glm53-1104` on each Spark (~176 GiB;
the recipe rsyncs the head's copy to the workers). The 2 TB USB SSD per node
mounted at `/archive` is for spare checkpoints / experiment copies — the
internal NVMe stays for the live cache.

## The disk (same on all three nodes)

2 TB USB SSD (Fikwot FP80 class enclosure, USB 3.2 Gen2x2). **ext4 is
required** (HF cache is symlink-based; exFAT/NTFS will not work).

```bash
sudo wipefs -a /dev/sda
sudo pvcreate /dev/sda && sudo vgcreate archive /dev/sda
sudo lvcreate -y -l 100%FREE -n archive archive
sudo mkfs.ext4 -F /dev/mapper/archive-archive
sudo mkdir -p /archive /archive/models
echo "UUID=$(sudo blkid -s UUID -o value /dev/mapper/archive-archive)  /archive  ext4  defaults,noatime,nofail,x-systemd.device-timeout=10  0  2" | sudo tee -a /etc/fstab
sudo mount /archive && sudo chown kambiz:kambiz /archive /archive/models
```

`nofail` keeps the Spark booting when the disk is unplugged — archive
operations then just refuse. Verify: `findmnt /archive` after a reboot.

## What goes where

- `/srv/mia/glm53-1104` — live weights the engine loads (per node).
- `/archive/models` — restorable copies / spare checkpoints.
- `/archive/tensorfold` — recipe state or experiment trees you want off NVMe.

There is no archive helper tool on this branch (the vLLM archive/TUI pair that
archived per-model cache lives on `main`, for the 2-node multi-stack setup).

# Proposed IAP-only SSH access for the experiment VM

Status: user chose **leave the firewall unchanged** on 2026-11-14.
**Not applied. Do not execute these commands without new explicit authorization.**

Read-only Cloud Shell inspection established:

- Project: `utility-tempo-512916-r8`.
- VM: `dl-gpu2-us-central1-c`, zone `us-central1-c`, status `RUNNING`.
- Network: `dl-vpc`; subnet: `dl-subnet`; internal IP: `10.0.0.11`.
- The VM has no external IP and no network tags.
- The existing `dl-allow-ssh-https` ingress rule allows TCP 22/443 from
  `0.0.0.0/0` only for the `https-server` target tag. It does not apply to this VM.
- Serial output shows cloud-init completed. Browser SSH passed authorization
  but remained at “Establishing connection to SSH server”. GPU readiness is
  not yet verified and no experiments have been launched.

## Proposed change

Create a separate rule allowing TCP 22 from Google's IAP forwarding range only,
then attach its dedicated target tag to this VM. This does not add a public IP,
open port 443, or change IAM/SSH authentication. Do not add `https-server` as a
shortcut, because that would apply the existing broader rule.

Browser-control policy requires explicit confirmation before applying this
security-sensitive access change. The commands below are review material, not
instructions to bypass that confirmation.

```bash
gcloud compute firewall-rules create ir-iap-dl-gpu2-central1c \
  --project=utility-tempo-512916-r8 \
  --network=dl-vpc \
  --direction=INGRESS \
  --action=ALLOW \
  --rules=tcp:22 \
  --source-ranges=35.235.240.0/20 \
  --target-tags=ir-iap-dl-gpu2-central1c

gcloud compute instances add-tags dl-gpu2-us-central1-c \
  --project=utility-tempo-512916-r8 \
  --zone=us-central1-c \
  --tags=ir-iap-dl-gpu2-central1c
```

Before application, confirm no other VM carries this dedicated tag. After
application, inspect the resulting rule and VM tags, then retry browser SSH.
Further IAM or network changes require separate diagnosis and authorization.

Source: [Google Cloud IAP TCP forwarding documentation](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding).

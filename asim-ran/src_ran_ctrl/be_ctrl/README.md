# be_ctrl — the RAN controller

Cell association, scheduling, CQI/MCS link adaptation, HARQ, and
PHY/channel-emulation orchestration, driven per slot through the `_ran`
bindings.  Behavior is configured by the user-owned `config_ran.json`
(see the repository README).
